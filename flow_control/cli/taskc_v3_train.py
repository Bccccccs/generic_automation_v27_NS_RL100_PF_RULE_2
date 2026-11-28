"""Execute frozen-v3 RMS-only causal RL, exact enumeration and paired diagnostics."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import time
from zoneinfo import ZoneInfo

REPO=Path(__file__).resolve().parents[2]


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir",type=Path,default=REPO/"artifacts/taskB_v3_model_20261125_trial01")
    parser.add_argument("--output-root",type=Path,default=REPO/"artifacts")
    parser.add_argument("--episodes-per-seed",type=int,default=100)
    parser.add_argument("--seconds-per-seed",type=float,default=120)
    args=parser.parse_args(argv)
    if not 1<=args.episodes_per_seed<=100 or not 0<args.seconds_per_seed<=120:
        parser.error("First RMS-only trial is capped at 100 episodes / 120 seconds per seed")
    for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[name]="1"
    # The training runtime is CPU-only. CuPy is used separately for exhaustive deterministic evaluation.
    import numpy as np
    import torch
    from flow_control.taskc.rl_trial import write_json,sha256
    from flow_control.taskc.v3_rms import FrozenV3,sequence_id,FREEZE_SHA
    from flow_control.taskc.v3_rms_trial import (
        preflight,train_seed,random_search,numerical_enum_audit,diagnose,SEEDS,SELECTION,DIAGNOSTIC)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    args.output_root.mkdir(parents=True,exist_ok=True)
    date=datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d")
    for index in range(1,10000):
        out=args.output_root/f"taskC_v3_rms_{date}_trial{index:02d}"
        try:
            out.mkdir()
            break
        except FileExistsError:
            continue
    print(out,flush=True)
    begin=time.monotonic()
    phase="REGISTERED"
    def state(status,**extra):
        write_json(out/"state.json",dict(status=status,phase=phase,pid=os.getpid(),
            elapsed_s=time.monotonic()-begin,updated_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            rl_ready=False,cfd_replacement_accepted=False,sealed_read=False,**extra))
    source_files=["scripts/workflow.py","flow_control/cli/taskc_v3_train.py",
        "flow_control/taskc/v3_rms.py","flow_control/taskc/v3_rms_trial.py",
        "flow_control/taskc/v3_native.cpp","flow_control/taskc/v3_enumerate.cu"]
    write_json(out/"experiment_contract.json",dict(
        status="REGISTERED_BEFORE_MODEL_EVALUATION",model=str(args.model_dir),freeze_sha256=FREEZE_SHA,
        objective="RMS only: G=(paired off RMS-action RMS)/paired off RMS",mean_reward_weight=0,
        gas_reward_weight=0,mass_budget_kg=.286,force_definition="six absolute +Z report forces summed before global demeaned RMS",
        start_s=.6,end_s=1.1,dt_s=.0001,control_slots=4,slot_s=.05,terminal_off_s=.3,
        observation="150 ordered causal 1ms six-force bins with validity mask, previous six-command, clock, mass remaining; 1058 values",
        training_seeds=list(SEEDS),selection_noise=list(SELECTION),diagnostic_noise=list(DIAGNOSTIC),
        initialization="independent random initialization per seed",gamma=1,
        episodes_per_seed=args.episodes_per_seed,seconds_per_seed=args.seconds_per_seed,
        random_search="same completed episodes and training innovation streams as corresponding RL seed; at most same 120s",
        enumeration="all 13^4 sequences, deterministic expectation-curve metric only, GPU0 in batches128, 900s cap",
        selection="best mean per-trajectory G on selection bank at episodes50/100, ties earliest; last complete checkpoint fallback",
        final_diagnostic="freeze before fresh noise, 64 matched feedback innovations per policy and fixed candidate; final does not select",
        numerical_tolerance_N=.002,physical_initial_states=1,
        known_CFD="J09->J02 +1.43kg/s each100ms: RMS reduction941.375N,5.152%; existing prospective control only",
        code_sha256={name:sha256(REPO/name) for name in source_files},
        resource="CPU single-thread learner and on-demand environment, GPU0 only deterministic enumeration",
        rl_ready=False,cfd_replacement_accepted=False,sealed_read=False))
    old_term=signal.signal(signal.SIGTERM,lambda signum,frame: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        state("RUNNING")
        model=FrozenV3(args.model_dir,out)
        phase="PREFLIGHT"
        state("RUNNING")
        preflight(model,out)
        phase="ENUMERATING"
        state("RUNNING")
        sequences,metrics=model.enumerate_gpu(out)
        numerical_enum_audit(model,sequences,metrics,out)
        # Determine fixed candidates using only the registered deterministic enumeration.
        best=int(np.argmin(metrics[:,1]))
        single=[]
        for row,seq in enumerate(sequences):
            nonzero=seq[seq>0]
            if len(nonzero) and np.all(nonzero==nonzero[0]):
                loc=np.flatnonzero(seq)
                if np.array_equal(loc,np.arange(loc[0],loc[-1]+1)):
                    single.append(row)
        fixed_single=min(single,key=lambda row:metrics[row,1])
        fixed={"off":[0,0,0,0],"known_J09_J02":[6,6,2,2],
               "deterministic_best_sequence":sequences[best].tolist(),
               "best_fixed_single":sequences[fixed_single].tolist()}
        policies={}
        training=[]
        phase="TRAINING"
        for seed in SEEDS:
            state("RUNNING",seed=seed)
            dest=out/f"seed_{seed}"
            dest.mkdir()
            net,result=train_seed(model,seed,dest,args.episodes_per_seed,args.seconds_per_seed)
            policies[seed]=net
            training.append(result)
            fixed[f"random_seed{seed}"]=random_search(model,seed,result["episodes"],dest,args.seconds_per_seed)
        write_json(out/"training_results.json",training)
        phase="FROZEN_DIAGNOSTICS"
        state("RUNNING")
        summary,feedback=diagnose(model,policies,fixed,out)
        write_json(out/"result.json",dict(status="COMPLETED_PROXY_ONLY",summary=summary,feedback=feedback,
            training=training,deterministic_best=best,known_sequence_id=sequence_id([6,6,2,2]),
            rl_ready=False,cfd_replacement_accepted=False,sealed_read=False))
        phase="COMPLETED"
        state("COMPLETED_PROXY_ONLY")
        return 0
    except KeyboardInterrupt:
        state("USER_INTERRUPTED",automatic_resume=False)
        return 130
    except Exception as error:
        state("FAILED",error=str(error))
        raise
    finally:
        signal.signal(signal.SIGTERM,old_term)

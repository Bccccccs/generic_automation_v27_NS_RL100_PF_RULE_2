"""Explore signed single/pair actions with legal-action masked DQN."""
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
    parser.add_argument("--episodes-per-seed",type=int,default=200)
    parser.add_argument("--seconds-per-seed",type=float,default=240)
    parser.add_argument("--exploration",choices=("uniform","grouped"),default="uniform")
    parser.add_argument("--noise-offset",type=int,default=0)
    args=parser.parse_args(argv)
    if not 1<=args.episodes_per_seed<=200 or not 0<args.seconds_per_seed<=240:
        parser.error("Expanded pilot budget: at most200 episodes and240 seconds per seed")
    for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
        os.environ[name]="1"
    import numpy as np
    import torch
    from flow_control.taskc.rl_trial import sha256,write_json
    from flow_control.taskc.v3_combinations import ComboV3,build_catalog
    from flow_control.taskc import v3_combo_trial as trial
    trial.configure_noise_banks(args.noise_offset)
    from flow_control.taskc.v3_combo_trial import (preflight,beam_search,train_seed,random_search,
                                                diagnose,SEEDS,SELECTION,DIAGNOSTIC)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    date=datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d")
    args.output_root.mkdir(parents=True,exist_ok=True)
    for i in range(1,10000):
        out=args.output_root/f"taskC_v3_combinations_{date}_trial{i:02d}"
        try:out.mkdir();break
        except FileExistsError:continue
    print(out,flush=True)
    started=time.monotonic();phase="REGISTERING"
    def state(status,**extra):
        write_json(out/"state.json",dict(status=status,phase=phase,pid=os.getpid(),
            elapsed_s=time.monotonic()-started,updated_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            rl_ready=False,cfd_replacement_accepted=False,sealed_read=False,**extra))
    state("RUNNING")
    spec=build_catalog(args.model_dir);write_json(out/"action_catalog.json",spec)
    source_names=("scripts/workflow.py","flow_control/cli/taskc_v3_combinations.py",
        "flow_control/taskc/v3_rms.py","flow_control/taskc/v3_combinations.py",
        "flow_control/taskc/v3_combo_trial.py","flow_control/taskc/v3_combo_native.cpp",
        "flow_control/taskc/v3_combo_search.cu","flow_control/taskc/v3_rms_trial.py")
    write_json(out/"experiment_contract.json",dict(
        model=str(args.model_dir),freeze_sha256="e0e56af46a2bf4456a7f3200d2231b224b4576cde50f9c1087be8e2a8a10602d",
        action_catalog_sha256=sha256(out/"action_catalog.json"),actions=len(spec["records"]),
        rule="six ports; at most2 active; instantaneous abs flow<=2.86kg/s; abs mass<=.286kg",
        mixed_sign="each active port at most1.43kg/s; flag as proxy exploration",
        horizon_s=[.6,1.1],decision_slots=4,slot_s=.05,recovery_s=.3,native_dt_s=.0001,
        goal="RMS only, sum six absolute forces before full-window demeaning; gamma1 potential differences",
        network="1058->64->64->catalog_count, random initialization",
        mask="applied to exploration, exploitation, and Double DQN next-action bootstrap; terminal mask off-only",
        seeds=list(SEEDS),episodes_per_seed=args.episodes_per_seed,seconds_per_seed=args.seconds_per_seed,
        exploration=args.exploration,noise_offset=args.noise_offset,
        followup_reason="uniform trial training:0/600 first-two-off;484/600 budget exhausted by150ms" if args.exploration=="grouped" else None,
        random="match each corresponding actual RL completed episode count and training innovations",
        selection_noise=list(SELECTION),diagnostic_noise=list(DIAGNOSTIC),
        selection="max mean trajectory G on16 selection innovations at50/100/150/200; tie earlier",
        beam="8 retained per used-mass stratum, deterministic full-window RMS; top16 selection-bank reevaluation; heuristic",
        final="freeze all candidates then64 fresh common innovations; no diagnostic feedback into selection",
        old_controls="old13 deterministic best, frozen oldRL43 and nominal, knownJ09->J02",
        independent_screen="read-only selected controls from taskC_signed_combo_screen_20261125_trial01; do not repeat template screen",
        source_sha256={name:sha256(REPO/name) for name in source_names},
        physical_initial_states=1,rl_ready=False,cfd_replacement_accepted=False,sealed_read=False))
    previous=signal.signal(signal.SIGTERM,lambda signum,frame: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        model=ComboV3(args.model_dir,out,spec)
        phase="PREFLIGHT";state("RUNNING")
        preflight(model,out)
        phase="BEAM_SEARCH";state("RUNNING")
        optimized=beam_search(model,out)
        fixed={"off":[0,0,0,0],"known_J09_J02":[6,6,2,2],
               "old13_best_fixed":[8,9,7,2],"old_RL43_nominal":[12,2,7,2],**optimized}
        # Reuse the independent screen winner only as a frozen fixed control.
        screen=REPO/"artifacts/taskC_signed_combo_screen_20261125_trial01/selection_lock.json"
        imported=[]
        if screen.exists():
            rows=json.loads(screen.read_text())
            for row in rows:
                sequence=[]
                for flow in row["slots"]:
                    distances=np.max(abs(model.actions-np.array(flow)),axis=1)
                    found=np.flatnonzero(distances<1e-9)
                    if not len(found):break
                    sequence.append(int(found[0]))
                if len(sequence)==4 and model.cost_units[sequence].sum()<=8:
                    imported.append(dict(actions=sequence,**row))
            if imported:
                winner=min(imported,key=lambda r:r["point_rms_N"])
                fixed["independent_screen_control"]=winner["actions"]
                write_json(out/"independent_screen_import.json",dict(source=str(screen),sha256=sha256(screen),
                    criterion="lowest previously locked deterministic point RMS; final bank unused",selected=winner))
        policies={};training=[]
        for seed in SEEDS:
            phase="TRAINING";state("RUNNING",seed=seed)
            target=out/f"seed_{seed}";target.mkdir()
            net,result=train_seed(model,seed,target,args.episodes_per_seed,args.seconds_per_seed,args.exploration)
            policies[seed]=net;training.append(result)
            phase="MATCHED_RANDOM";state("RUNNING",seed=seed)
            fixed[f"random_seed{seed}"]=random_search(model,seed,result["episodes"],target,args.seconds_per_seed,args.exploration)
        write_json(out/"training_results.json",training)
        phase="FROZEN_DIAGNOSTIC";state("RUNNING")
        legacy=REPO/"artifacts/taskC_v3_rms_20261125_trial02/seed_43/policy.pt"
        summary,feedback=diagnose(model,policies,fixed,legacy,out)
        write_json(out/"result.json",dict(status="COMPLETED_PROXY_ONLY",summary=summary,feedback=feedback,
            training=training,rl_ready=False,cfd_replacement_accepted=False,sealed_read=False))
        phase="COMPLETED";state("COMPLETED_PROXY_ONLY")
        return 0
    except KeyboardInterrupt:
        state("USER_INTERRUPTED",automatic_resume=False);return 130
    except Exception as exc:
        state("FAILED",error=str(exc));raise
    finally:
        signal.signal(signal.SIGTERM,previous)

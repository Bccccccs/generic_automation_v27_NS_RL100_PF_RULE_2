"""在两张 GPU 上用冻结力模型探索 24 口组合及两次因果反馈决策。"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from flow_control.cli.taskb_deep24 import checked
from flow_control.cli.taskb_spatial24 import FLAGS, ROOT, save, table
from flow_control.cli.taskc_deep24 import FIT_ROWS, LATE_ORIGINS, START, read_reference
from flow_control.rom.taskb_ssnn_data import SOLVER_DT, sha256
from flow_control.rom.taskb_spatial24 import pack_commands
from flow_control.taskc import deep24_feedback as old
from flow_control.taskc import combo24_bank as bank, combo24_gpu as gpu, combo24_rl as learner

MODELS = ("attention64", "local")
DEVICES = (0, 1)
SEEDS = (17, 29, 43)
UPDATES, BATCH, SLATE_SIZE = 400, 256, 48
NOISE = dict(train=(28401, 512), selection=(28402, 128), final=(28403, 512))
EMPIRICAL_SEED = 28404
MODES = ("feedback", "startup_only")
OLD_TRIAL = ROOT/"artifacts/taskC_deep24_feedback_20261127_trial01"


def stamp():
    return datetime.now(timezone.utc).isoformat()


def state(out, stage, **detail):
    value = dict(stage=stage, pid=os.getpid(), updated_utc=stamp(), **detail)
    tmp = out/"state.tmp"
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(out/"state.json")


def fingerprint_contract(model, out, workers):
    files = [Path(__file__), Path(bank.__file__), Path(gpu.__file__), Path(learner.__file__),
             Path(old.__file__), ROOT/"scripts/workflow.py", ROOT/"flow_control/rom/taskb_deep24.py",
             ROOT/"flow_control/rom/taskb_spatial_refine.py", ROOT/"flow_control/rom/taskb_spatial24.py"]
    save(out/"experiment.json", dict(registered_utc=stamp(), model=str(model.resolve()),
         model_lock_sha256=sha256(model/"model_lock.json"), old_policy_lock_sha256=sha256(OLD_TRIAL/"policy_lock.json"),
         cpu_workers=workers, gpu_indices=DEVICES, native_dt_s=SOLVER_DT, slot_steps=[1000,1000], recovery_steps=3000,
         single_levels_kg_s=[-.715,.715,-1.43,1.43], pair_level_abs_kg_s=.715, max_abs_mass_kg=.286,
         actions=1201, pairs_in_full_domain=1201**2, shortlist=48, shortlist_pairs=48**2,
         screening="all legal first pulses then off; use training backgrounds only; reserve all legacy actions, coverage and diversity",
         agent="two categorical decisions; train from scratch with class-balanced exploration; force history 100 ms, bins 10 ms",
         reward="smaller of the two model-specific paired reductions in 500 ms centered RMS of total force, N",
         train_background="equal counts: random phases and overlapping empirical time blocks from (0.6,2.4] s only",
         background_seeds=NOISE, empirical_seed=EMPIRICAL_SEED, seeds=SEEDS, updates=UPDATES, batch=BATCH,
         selection="per-policy highest mean worst-model gain on common selection backgrounds; compare models using each model's own observations",
         random_control="each seed same training episodes and sampled backgrounds, independent grouped random actions",
         final="fresh spectrum-matched draws plus four previously seen real all-off windows for regression; latter only after freeze",
         historical_origins=LATE_ORIGINS, signed_interaction="attention model sums separate positive and negative branch responses",
         zero_new_cfd=True, sealed_read=False, **FLAGS, source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in files}))


def train_background(trace):
    synthetic = old.noise_bank(trace, *NOISE["train"])
    rng = np.random.default_rng(EMPIRICAL_SEED)
    length = old.HISTORY + old.STEPS
    starts = rng.integers(len(trace)-length+1, size=len(synthetic.total))
    empirical = old.Backgrounds.from_windows(trace[i:i+length] for i in starts)
    return old.Backgrounds(*(np.concatenate([getattr(synthetic, k), getattr(empirical, k)])
                             for k in ("before","during","total"))), starts


def paired_gains(background, totals):
    with ThreadPoolExecutor(2) as pool:
        jobs = {m:pool.submit(gpu.gains_N, background.total, totals[m], d) for d,m in zip(DEVICES,MODELS)}
        result = {m:job.result() for m,job in jobs.items()}
    for m in MODELS:
        trial = np.unique(np.linspace(0, len(totals[m])-1, 9).astype(int))
        off = background.total[:5]
        direct = off.std(1)[:,None] - (off[:,None,:]+totals[m][trial]).std(2)
        np.testing.assert_allclose(result[m][:5,trial], direct, rtol=1e-8, atol=.001)
    return result


def native_bank(model, actions, pairs, workers, out, label):
    state(out, label, completed=0, scheduled=len(pairs))
    started = time.monotonic()
    def report(done, total):
        if done % 100 == 0 or done == total:
            state(out, label, completed=done, scheduled=total, elapsed_s=round(time.monotonic()-started,1))
            print(f"{label} {done}/{total}", flush=True)
    total, prefix, receipt = bank.build_bank(model, actions, pairs, workers, DEVICES, progress=report)
    save(out/f"{label}_gpu_audit.json", receipt)
    for m in MODELS:
        assert total[m].shape == (len(pairs),old.STEPS) and prefix[m].shape == (len(pairs),60)
        if not np.isfinite(total[m]).all() or not np.isfinite(prefix[m]).all():
            raise ValueError("模型预测包含非有限力")
        np.testing.assert_allclose(total[m][0], 0., atol=1e-7, rtol=0)
    return total, prefix


def training(out, train, select, prefix, rewards, select_r, groups, trace):
    target = np.minimum(*(rewards[m] for m in MODELS))
    center, scale = trace.mean(0), np.maximum(trace.std(0), 1.)
    def fit_one(seed, mode, device):
        fb = mode == "feedback"
        w, history = learner.train(seed, train, prefix[MODELS[0]], target, groups, center, scale,
                                   feedback=fb, device=device, updates=UPDATES, batch_size=BATCH)
        path = out/f"{mode}_s{seed}.npz"
        np.savez(path, **w)
        with np.load(path, allow_pickle=False) as stored:
            restored = {k:stored[k] for k in stored.files}
        scores = []
        for m in MODELS:
            idx = learner.choose(restored, select, prefix[m], feedback=fb, device=device)
            scores.append(select_r[m][np.arange(len(idx)), idx])
        selection = float(np.minimum(*scores).mean())
        print(f"{mode} seed {seed}, selection {selection:.1f} N, GPU {device}", flush=True)
        return dict(mode=mode, seed=seed, file=path.name, sha256=sha256(path),
                    selection_N=selection, device=device), history
    logs, entries, controls = [], [], []
    with ThreadPoolExecutor(2) as pool:
        for seed in SEEDS:
            jobs = [pool.submit(fit_one,seed,mode,device) for device,mode in zip(DEVICES,MODES)]
            random_id, audit = learner.matched_random(seed, target, groups, updates=UPDATES, batch_size=BATCH)
            scores = np.minimum(*(select_r[m][:,random_id] for m in MODELS))
            controls.append(dict(seed=seed, pair=int(random_id), selection_N=float(scores.mean()), audit=audit))
            for job in jobs:
                entry, history = job.result()
                if (history[-1]["background_sha256"] != audit["background_sha256"]
                        or history[-1]["episodes"] != audit["episodes"]):
                    raise ValueError("策略与随机搜索的采样回合或背景不匹配")
                entries.append(entry)
                logs.extend(dict(seed=seed, mode=entry["mode"], **row) for row in history)
    table(out/"training.csv", logs)
    chosen = {mode:max((e for e in entries if e["mode"]==mode),key=lambda e:e["selection_N"]) for mode in MODES}
    fixed = int(np.argmax(target.mean(axis=0)))
    random = int(max(controls,key=lambda e:e["selection_N"])["pair"])
    # Lock representative fixed controls before using final backgrounds. Include the strongest
    # unconditional fixed candidate and candidates that benefit different training phases.
    rank = np.argsort(-np.quantile(target, .8, axis=0), kind="stable")
    candidates = list(dict.fromkeys([fixed, *map(int,rank[:12])]))
    result = dict(created_utc=stamp(), selected=chosen, seeds=entries, fixed=fixed, matched_random=random,
                  random_controls=controls, fixed_candidates=candidates, slate_sha256=sha256(out/"slate.json"))
    save(out/"policy_lock.json",result)
    return result


def old_baseline(bg, prefix, indices):
    lock = json.loads((OLD_TRIAL/"policy_lock.json").read_text())
    file = OLD_TRIAL/f"feedback_s{lock['chosen']['feedback']['seed']}.pt"
    weights = torch.load(checked(file,lock["weights_sha256"][file.name]),weights_only=True,map_location="cpu")
    p = old.Policy(np.zeros(6),np.ones(6))
    p.load_state_dict(weights)
    choice = old.rollout(p.eval(),bg,old.Responses(np.empty(0),prefix[indices]))
    a,b = np.divmod(choice,len(indices))
    return indices[a]*len(prefix)+indices[b]


def final_scores(out, backgrounds, totals, prefix, slate, actions, labels, lock):
    local_actions = actions[slate]
    indices = np.array([np.flatnonzero(np.isclose(local_actions, row, atol=1e-12, rtol=0).all(1)).item()
                        for row in pack_commands(old.catalog()[0])])
    counts = len(slate)
    weights = {}
    for mode, entry in lock["selected"].items():
        with np.load(checked(out/entry["file"],entry["sha256"]),allow_pickle=False) as f:
            weights[mode] = {k:f[k] for k in f.files}
    rows, summary, comparisons, fixed_rows = [], [], [], []
    for group,bg in backgrounds.items():
        matrix = paired_gains(bg,totals)
        n = len(bg.before)
        ids, off = np.arange(n), bg.total.std(1)
        for device,m in zip(DEVICES,MODELS):
            r = matrix[m]
            policies = {mode:learner.choose(w,bg,prefix[m],feedback=mode=="feedback",device=device)
                        for mode,w in weights.items()}
            policies.update(off=np.zeros(n,int), fixed=np.full(n,lock["fixed"]), random_search=np.full(n,lock["matched_random"]),
                            previous_six=old_baseline(bg,prefix[m],indices),
                            shuffled=learner.choose(weights["feedback"],bg,prefix[m],feedback=True,device=device,permutation=np.roll(ids,1)),
                            hindsight=r.argmax(1))
            values = {}
            for key, chosen in policies.items():
                gain = r[ids,chosen]
                direct = off - (bg.total + totals[m][chosen]).std(axis=1)
                np.testing.assert_allclose(direct,gain,rtol=1e-8,atol=.001)
                values[key] = gain
                first,second = np.divmod(chosen,counts)
                gas = .1*(abs(local_actions[first]).sum(1) + abs(local_actions[second]).sum(1))
                if gas.max() > .286+1e-10:
                    raise ValueError("回合用气超限")
                pct = 100*gain/off
                summary.append(dict(group=group,model=m,policy=key,n=n,mean_gain_N=float(gain.mean()),
                                    mean_gain_pct=float(pct.mean()),improved=int((gain>.001).sum()),worsened=int((gain<-.001).sum()),
                                    p10_gain_N=float(np.quantile(gain,.1)),worst_gain_N=float(gain.min()),
                                    mean_abs_mass_kg=float(gas.mean()),unique_sequences=len(np.unique(chosen))))
                for j in ids:
                    rows.append(dict(group=group,episode=int(j),origin_s=LATE_ORIGINS[j] if group=="historical" else "",
                                     model=m,policy=key,action1=labels[slate[first[j]]],action2=labels[slate[second[j]]],
                                     off_rms_N=off[j],controlled_rms_N=off[j]-gain[j],gain_N=gain[j],gain_pct=pct[j],mass_kg=gas[j]))
            rng = np.random.default_rng(28128)
            boot = rng.integers(n,size=(2000,n)) if group=="noise" else None
            for key in ("startup_only","random_search","fixed","previous_six","shuffled","off"):
                diff = values["feedback"]-values[key]
                interval = np.quantile(diff[boot].mean(1),[.025,.975]) if boot is not None else ("","")
                comparisons.append(dict(group=group,model=m,reference=key,mean_difference_N=float(diff.mean()),
                                        ci_low_N=interval[0],ci_high_N=interval[1],better=int((diff>.001).sum())))
            for index in lock["fixed_candidates"]:
                a,b = divmod(index,counts)
                x = r[:,index]
                fixed_rows.append(dict(group=group,model=m,action1=labels[slate[a]],action2=labels[slate[b]],
                                       mean_gain_N=x.mean(),improved=int((x>.001).sum()),n=n,mean_gain_pct=(100*x/off).mean()))
    for file, data in (("rollouts",rows),("summary",summary),("paired_comparisons",comparisons),("fixed_candidates",fixed_rows)):
        table(out/(file+".csv"),data)


def run(args):
    d = args.out
    d.mkdir(parents=True,exist_ok=False)
    started = time.monotonic()
    try:
        torch.set_num_threads(1)
        fingerprint_contract(args.model,d,args.workers)
        state(d,"preflight")
        import cupy as cp
        inventory = []
        for device in DEVICES:
            with cp.cuda.Device(device):
                prop = cp.cuda.runtime.getDeviceProperties(device)
                inventory.append(dict(device=device,name=prop["name"].decode(),memory_bytes=int(prop["totalGlobalMem"])))
        save(d/"devices.json",dict(cupy=cp.__version__,devices=inventory,host=os.uname().nodename,
                                   nvidia_smi=subprocess.check_output(["nvidia-smi","-L"],text=True)))
        lock = json.loads((args.model/"model_lock.json").read_text())
        file = checked(args.model/"off_reference.csv",lock["off_sha256"])
        trace = read_reference(file,FIT_ROWS)
        train,starts = train_background(trace)
        np.save(d/"empirical_train_start_offsets.npy",starts)
        selection = old.noise_bank(trace,*NOISE["selection"])
        actions,labels,groups = bank.catalog()
        ids = np.arange(len(actions))
        singles,pulse_prefix = native_bank(args.model,actions,[(int(i),0) for i in ids],args.workers,d,"pulses")
        r = paired_gains(train,singles)
        slate = list(map(int,bank.select_slate(actions,groups,r[MODELS[0]],r[MODELS[1]],size=SLATE_SIZE)))
        if (len(set(slate))!=SLATE_SIZE or slate[0]!=0 or not actions[slate].any(0).all()):
            raise ValueError("候选集需要48个不同动作、全关在首位、覆盖24口")
        table(d/"pulse_screen.csv",[dict(index=int(i),action=labels[i],group=groups[i],selected=int(i in slate),
              deep_train_mean_N=r[MODELS[0]][:,i].mean(),local_train_mean_N=r[MODELS[1]][:,i].mean(),
              robust_train_p80_N=np.quantile(np.minimum(r[MODELS[0]][:,i],r[MODELS[1]][:,i]),.8)) for i in ids])
        save(d/"slate.json",dict(created_utc=stamp(),indices=slate,labels=[labels[i] for i in slate],
                                commands=actions[slate].tolist(),groups=[groups[i] for i in slate]))
        pairs = list(product(slate,repeat=2))
        totals,first = native_bank(args.model,actions,pairs,args.workers,d,"sequences")
        prefix,errors = {},{}
        for m in MODELS:
            prefix[m] = pulse_prefix[m][slate]
            err = float(abs(first[m].reshape(SLATE_SIZE,SLATE_SIZE,60)-prefix[m][:,None,:]).max())
            if err>.005:
                raise ValueError(f"{m} 的第二动作改变了首槽历史 {err} N")
            errors[m] = err
        save(d/"causality.json",dict(max_prefix_bin_error_N=errors,checked_pairs=len(pairs)))
        np.savez(d/"response_bank.npz",**totals,**{m+"_prefix":p for m,p in prefix.items()})
        state(d,"learning")
        rewards = paired_gains(train,totals)
        select_r = paired_gains(selection,totals)
        locks = training(d,train,selection,prefix,rewards,select_r,[groups[i] for i in slate],trace)
        state(d,"scoring_frozen_policy")
        diagnostic = old.noise_bank(trace,*NOISE["final"])
        full = read_reference(file,round((max(LATE_ORIGINS)-START)/SOLVER_DT)+old.STEPS)
        ticks = [round((origin-START)/SOLVER_DT) for origin in LATE_ORIGINS]
        historical = old.Backgrounds.from_windows(full[t-old.HISTORY:t+old.STEPS] for t in ticks)
        final_scores(d,dict(noise=diagnostic,historical=historical),totals,prefix,slate,actions,labels,locks)
        receipts = {p:sha256(d/p) for p in ("experiment.json","policy_lock.json","pulse_screen.csv","slate.json",
                    "response_bank.npz","training.csv","pulses_gpu_audit.json","sequences_gpu_audit.json","causality.json",
                    "summary.csv","rollouts.csv","fixed_candidates.csv","paired_comparisons.csv")}
        save(d/"result.json",dict(status="COMPLETED_PROXY_ONLY",elapsed_s=time.monotonic()-started,
                                 receipts_sha256=receipts,star_steps=0,sealed_read=False,**FLAGS))
        state(d,"COMPLETED_PROXY_ONLY")
    except KeyboardInterrupt:
        state(d,"USER_INTERRUPTED",automatic_resume=False)
        raise
    except Exception as exc:
        state(d,"FAILED",error=str(exc))
        raise


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,default=ROOT/"artifacts/taskB_deep24_20261127_trial01/full")
    p.add_argument("--workers",type=int,default=24)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args(argv)
    if args.workers<2:
        p.error("双卡并行至少需要两个 worker")
    run(args)
    return 0

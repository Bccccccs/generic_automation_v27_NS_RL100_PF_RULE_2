"""配对复核两组冻结策略在 0.1 ms 原生代理上的长程信用分配效果。"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import torch

from flow_control.cli import taskc_long_native_eval as native
from flow_control.cli.taskb_deep24 import checked
from flow_control.cli.taskb_spatial24 import FLAGS, ROOT, save, table
from flow_control.rom.taskb_ssnn_data import sha256
from flow_control.taskc import long_background, long_native, long_rl

TRIAL = ROOT/"artifacts/taskC_long_credit_20261127_trial01"
REG = TRIAL.with_name(TRIAL.name+"_preregistered.json")
POLICIES = ("lambda090","lambda100","off","old_six")
LAMBDA = {"lambda090":.90,"lambda100":1.00}
MODELS = native.MODELS
WINDOWS = {"full":(0,103), "first_half":(0,50), "second_half":(50,100), "recovery":(100,103)}
COMPARISONS = (("lambda100","lambda090"),("lambda100","off"),("lambda100","old_six"),("lambda090","off"),("lambda090","old_six"))
SLOT, DT = native.SLOT,native.DT
STATE = {}


def lock_inputs(trial):
    base = native.frozen_inputs(native.DEFAULT_TRIAL)
    lock_file = trial/"credit_policy_lock.json"
    lock = native.read_json(lock_file)
    if (lock["slots"], lock["slot_s"], lock["recovery_slots"], lock["total_budget_units"],
            lock["mass_unit_kg"]) != (100,.1,3,80,.0715):
        raise ValueError("训练冻结的决策时间或总预算不一致")
    if lock["slate_sha256"]!=base["catalogue"]["sha256"] or lock["model_lock_sha256"]!=base["model_lock"]["sha256"]:
        raise ValueError("训练冻结的动作目录或代理模型不一致")
    checked(trial/lock["slate_file"],lock["slate_sha256"])
    experiment = checked(trial/lock["experiment_file"],lock["experiment_sha256"])
    contract = native.read_json(experiment)
    if lock["gamma"]!=1.0 or contract["gamma"]!=1.0 or contract["budget"]["prefix_limit"] is not None:
        raise ValueError("训练冻结的折扣或用气规则不一致")
    if native.read_json(REG)["background_seed"] in {pair[0] for pair in contract["background_splits"].values()}:
        raise ValueError("原生背景种子与训练或选型冲突")
    selected = lock["selected"]
    weights = {}
    for policy in POLICIES[:2]:
        entry = selected[policy]
        if (entry["gae_lambda"]!=LAMBDA[policy] or lock["groups"][policy]["gae_lambda"]!=LAMBDA[policy]
                or entry["feedback"] is not True or entry["prefix_limit"] is not None):
            raise ValueError(f"{policy} 的冻结训练定义与登记规则不一致")
        weights[policy] = dict(path=str(checked(trial/entry["file"],entry["sha256"])),sha256=entry["sha256"],seed=entry["seed"],
                               gae_lambda=entry["gae_lambda"],selection_mean_N=entry["selection_mean_N"])
    if len({r["sha256"] for r in weights.values()}) != 2:
        raise ValueError("两组需有各自的冻结权重")
    return dict(base=base,weights=weights,policy_lock=dict(path=str(lock_file),sha256=sha256(lock_file)),
                registration=dict(path=str(REG),sha256=sha256(REG)),
                experiment=dict(path=str(experiment),sha256=sha256(experiment)),
                sources=dict(**native.source_hashes(), **{"cli/taskc_long_credit_eval":sha256(Path(__file__))}))


def init(out, frozen, device):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spec = native.load_policies(frozen["base"])
    weights = {}
    for policy,entry in frozen["weights"].items():
        with np.load(checked(Path(entry["path"]),entry["sha256"]),allow_pickle=False) as data:
            weights[policy] = dict(data)
    STATE.update(out=out,spec=spec,weights=weights,device=device,engines={},
                 backgrounds=np.load(out/"backgrounds_1ms.npy",mmap_mode="r"))


def choose_policy(spec, weights):
    def choose(history, previous, previous2, remaining, step):
        observed = history.reshape(100,10,6).mean(1)
        return int(long_rl.decision(weights,observed,spec.actions,previous,previous2,remaining,step,100,
                                    feedback=True)[0])
    return choose


def drive(engine, bg, spec, weights, policy, episode):
    choose = (choose_policy(spec,weights[policy]) if policy in ("lambda090","lambda100") else
              native.Controller(spec,policy,100,"synthetic",episode))
    ids,delta = native.closed_loop(engine,bg,100,choose,spec.actions,spec.costs)
    cost = spec.costs[ids]
    if cost.sum()>80 or cost[100:].any():
        raise ValueError(f"{policy} 的分段或总气量违规")
    return ids,delta


def representative(out, model, policy):
    return out/f"episode000_{model}_{policy}.npz"


def evaluate(key):
    episode,model,policy = key
    w = STATE
    spec = w["spec"]
    if model not in w["engines"]:
        w["engines"][model] = long_native.NativeRollout(native.MODEL,w["device"],model)
    bg = np.repeat(w["backgrounds"][episode],10,axis=0).astype(np.float64)
    ids,delta = drive(w["engines"][model],bg,spec,w["weights"],policy,episode)
    if policy=="off" and delta.any():
        raise ValueError("全关增量应等于零")
    off,increment = bg[SLOT:].sum(1),delta.sum(1)
    commands = []
    spent = 0
    for s,i in enumerate(ids):
        spent += int(spec.costs[i])
        commands.append(dict(episode=episode,model=model,policy=policy,slot=s,action_id=int(i),
                             action=spec.labels[i],mass_kg=int(spec.costs[i])*long_rl.MASS_UNIT,
                             cumulative_mass_kg=spent*long_rl.MASS_UNIT,
                             **{f"J{j:02d}":v for j,v in enumerate(spec.actions[i],1)}))
    consumed = np.flatnonzero(spec.costs[ids].cumsum()==80)
    exhausted = round((int(consumed[0])+1)*.1, 4) if len(consumed) else None
    scores = []
    for window,(lo,hi) in WINDOWS.items():
        cut = slice(lo*SLOT,hi*SLOT)
        scores.append(dict(episode=episode,model=model,policy=policy,window=window,
                           **native.score(off[cut],increment[cut]),
                           mass_kg=int(spec.costs[ids[lo:hi]].sum())*long_rl.MASS_UNIT,
                           off_slots=int((ids[lo:hi]==0).sum()),budget_exhaustion_s=exhausted if window=="full" else None))
    if episode==0 and policy in ("lambda090","lambda100"):
        np.savez_compressed(representative(w["out"],model,policy),background=bg,ids=ids,delta=delta)
    return key,scores,commands


def batch(out, frozen, config, workers):
    keys = [(i,m,p) for i in range(config["background_count"]) for m in MODELS for p in POLICIES]
    devices = ("cuda:0","cuda:1","cpu")
    pools = {}
    results = {}
    try:
        for d in devices:
            pools[d] = ProcessPoolExecutor(workers,mp_context=mp.get_context("spawn"),initializer=init,
                                           initargs=(out,frozen,d))
        jobs = [pools[devices[(i+POLICIES.index(p))%2] if m=="attention64" else "cpu"].submit(evaluate,(i,m,p))
                for i,m,p in keys]
        for n,job in enumerate(as_completed(jobs),1):
            key,scores,commands = job.result()
            results[key] = scores,commands
            if n%16==0:
                print(f"{native.stamp()} 原生闭环 {n}/{len(keys)}",flush=True)
    finally:
        for pool in pools.values():
            pool.shutdown(wait=True,cancel_futures=True)
    table(out/"rollouts.csv",[r for k in keys for r in results[k][0]])
    table(out/"commands.csv",[r for k in keys for r in results[k][1]])
    return [r for k in keys for r in results[k][0]]


def summarize(out, rows, config):
    groups = defaultdict(list)
    for row in rows:
        groups[row["model"],row["window"],row["policy"]].append(row)
    sums = [dict(model=m,window=w,policy=p,**native.win_counts([r["gain_N"] for r in batch]),
                 **{f"mean_{k}":float(np.mean([r[k] for r in batch])) for k in
                    ("off_rms_N","controlled_rms_N","gain_N","gain_pct","mass_kg","off_slots")})
            for (m,w,p),batch in groups.items()]
    for row in sums:
        batch = groups[row["model"],row["window"],row["policy"]]
        times = [r["budget_exhaustion_s"] for r in batch if r["budget_exhaustion_s"] is not None]
        row.update(exhausted_episodes=len(times) if row["window"]=="full" else None,
                   mean_budget_exhaustion_s=float(np.mean(times)) if times else None)
    table(out/"summary.csv",sums)
    n = config["background_count"]
    indices = np.random.default_rng(config["bootstrap_seed"]).integers(n,size=(config["bootstrap_draws"],n))
    pairs,summary = [],[]
    for model in MODELS:
        for window in WINDOWS:
            for left,right in COMPARISONS:
                label = dict(model=model,window=window,left=left,right=right)
                a,b = groups[model,window,left],groups[model,window,right]
                diffs = np.array([[x["gain_N"]-y["gain_N"],x["gain_pct"]-y["gain_pct"]] for x,y in zip(a,b)])
                for x,y,values in zip(a,b,diffs):
                    assert x["episode"]==y["episode"] and x["off_rms_N"]==y["off_rms_N"]
                    pairs.append(dict(**label,episode=x["episode"],diff_N=values[0],diff_pp=values[1],
                                      left_mass_kg=x["mass_kg"],right_mass_kg=y["mass_kg"]))
                lo,hi = np.quantile(diffs[indices].mean(1),[.025,.975],axis=0)
                mean = diffs.mean(0)
                summary.append(dict(**label,mean_diff_N=mean[0],low_N=lo[0],high_N=hi[0],
                                    mean_diff_pp=mean[1],low_pp=lo[1],high_pp=hi[1],**native.win_counts(diffs[:,0])))
    table(out/"paired_episodes.csv",pairs)
    table(out/"paired_summary.csv",summary)
    return sums,summary


def replay(out,frozen):
    spec = native.load_policies(frozen["base"])
    checks = []
    for model,device in zip(MODELS,("cuda:0","cpu")):
        for policy in POLICIES[:2]:
            path = Path(frozen["weights"][policy]["path"])
            with np.load(path,allow_pickle=False) as data:
                weights = {policy:dict(data)}
            engine = long_native.NativeRollout(native.MODEL,device,model)
            with np.load(representative(out,model,policy),allow_pickle=False) as saved:
                ids,delta = drive(engine,saved["background"],spec,weights,policy,0)
                np.testing.assert_array_equal(ids,saved["ids"])
                checks.append(dict(model=model,policy=policy,device=device,decisions=100,steps=len(delta),
                                   **native.assert_agreement(saved["delta"],delta)))
    return checks


def report(out, summaries, paired, frozen, config):
    def fmt(row):
        return (f"| {row['model']} | {row['window']} | {row['mean_diff_N']:+.1f} | "
                f"[{row['low_N']:+.1f}, {row['high_N']:+.1f}] | {row['wins']}/{row['losses']}/{row['ties']} |\n")
    pairs = [r for r in paired if (r["left"],r["right"])==("lambda100","lambda090")]
    full = [r for r in pairs if r["window"]=="full"]
    if all(r["low_N"]>0 for r in full):
        verdict = "两种原生代理的整窗配对区间均支持λ=1.00 组改善。"
    elif all(r["high_N"]<0 for r in full):
        verdict = "两种原生代理的整窗配对区间均支持λ=0.90 组改善。"
    else:
        verdict = "整窗配对证据未在两种原生代理中给出一致、明确的方向。"
    text = ("# Task C 长程信用分配原生闭环复核\n\n"+verdict+"\n\n"
            "正值表示λ=1.00 组的六区合力去均值 RMS 更低。区间以相同背景逐对差为单位重采样。"
            "整窗含 300 ms 恢复。前后半程和恢复各自去均值，分段只作描述。\n\n"
            "| 模型 | 时窗 | λ=1.00 组相对λ=0.90 组（N） | 95% 配对区间（N） | 胜/负/平 |\n"
            "|---|---|---:|---:|---:|\n" + "".join(map(fmt,pairs)) +
            "\n| 模型 | 策略 | 整窗 RMS 平均降幅（N） | 前 5 s（kg） | 后 5 s（kg） | 整段（kg） | 平均耗尽（s） |\n"
            "|---|---|---:|---:|---:|---:|---:|\n")
    for model in MODELS:
        for policy in POLICIES:
            scores = {r["window"]:r for r in summaries if r["model"]==model and r["policy"]==policy}
            full_row = scores["full"]
            when = full_row["mean_budget_exhaustion_s"]
            when_text = f"{when:.2f}" if when is not None else "未耗尽"
            text += (f"| {model} | {policy} | {full_row['mean_gain_N']:.1f} | "
                     f"{scores['first_half']['mean_mass_kg']:.3f} | {scores['second_half']['mean_mass_kg']:.3f} | "
                     f"{full_row['mean_mass_kg']:.3f} | {when_text} |\n")
    text += (f"\n{config['background_count']} 条独立合成背景按 1 ms 桶持有至原生 0.1 ms。每种代理使用各自刚生成的闭环六区力。"
             "两组均可在全程自由分配 5.72 kg 预算。训练使用截断响应核，原生评分逐槽连续推进冻结代理。"
             "冻结代理的实际受控效果待配对 CFD 检验。本轮新增 CFD 为零，工程标志均为 false。\n\n"
             "下表为训练代理上用于冻结种子的 128 条选型背景评分。原生闭环使用预登记的新背景。\n\n"
             "| 策略 | 冻结种子 | 宽注意力（N） | 局部（N） |\n|---|---:|---:|---:|\n")
    for policy, entry in frozen["weights"].items():
        score = entry["selection_mean_N"]
        text += f"| {policy} | {entry['seed']} | {score['attention64']:.1f} | {score['local']:.1f} |\n"
    text += ("\n[逐回合和时窗](rollouts.csv) · [汇总](summary.csv) · [配对差](paired_summary.csv) · "
             "[逐槽命令](commands.csv) · [代表轨迹复放](replay.json) · [冻结收据](result.json)\n")
    (out/"README.md").write_text(text)


def run(trial,out,workers):
    config = native.read_json(REG)
    frozen = lock_inputs(trial)
    out.mkdir(exist_ok=False)
    try:
        save(out/"input_lock.json",dict(**frozen,design=config))
        ref = Path(frozen["base"]["reference"]["path"])
        trace = native.read_reference(ref,native.FIT_ROWS)
        bg = long_background.backgrounds(trace,config["background_seed"],config["background_count"],100)
        np.save(out/"backgrounds_1ms.npy",bg,allow_pickle=False)
        rows = batch(out,frozen,config,workers)
        summaries,paired = summarize(out,rows,config)
        torch.set_num_threads(1)
        save(out/"replay.json",dict(checks=replay(out,frozen),same_action_ids=True))
        report(out,summaries,paired,frozen,config)
        if lock_inputs(trial)!=frozen:
            raise ValueError("运行期间冻结输入或源码发生变化")
        contents = {p.name:sha256(p) for p in out.iterdir() if p.is_file()}
        save(out/"result.tmp",dict(status="COMPLETED_NATIVE_PROXY",completed_utc=native.stamp(),
                                 trajectories=len(rows)//len(WINDOWS),sha256=contents,cfd_steps=0,
                                 sealed_read=False,**FLAGS))
        (out/"result.tmp").replace(out/"result.json")
    except KeyboardInterrupt:
        save(out/"stopped.json",dict(status="INTERRUPTED",automatic_resume=False))
        raise
    except Exception as exc:
        save(out/"failure.json",dict(status="FAILED",error=repr(exc)))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial",type=Path,default=TRIAL)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--replay",action="store_true")
    parser.add_argument("--workers",type=int,default=6)
    args = parser.parse_args()
    out = args.out or args.trial/"native"
    if args.replay:
        torch.set_num_threads(1)
        print(json.dumps(replay(out,lock_inputs(args.trial)),indent=2))
        return
    if args.workers < 1:
        parser.error("进程数须为正")
    for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    run(args.trial,out,args.workers)


if __name__=="__main__":
    main()

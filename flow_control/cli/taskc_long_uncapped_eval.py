"""配对复核两组冻结策略在 0.1 ms 原生代理上的无累计气量预算效果。"""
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

from flow_control.cli import taskc_long_credit_eval as credit
from flow_control.cli import taskc_long_native_eval as native
from flow_control.cli.taskb_deep24 import checked
from flow_control.cli.taskb_spatial24 import FLAGS, ROOT, save, table
from flow_control.rom.taskb_ssnn_data import sha256
from flow_control.taskc import long_background, long_native, long_rl

TRIAL = ROOT/"artifacts/taskC_long_uncapped_20261127_trial01"
REG = TRIAL.with_name(TRIAL.name+"_preregistered.json")
POLICIES = ("capped","uncapped","off")

MODELS = native.MODELS
WINDOWS = {"full":(0,103), "first_half":(0,50), "second_half":(50,100), "recovery":(100,103)}
COMPARISONS = (("uncapped","capped"),("uncapped","off"),("capped","off"))
SLOT, DT = native.SLOT,native.DT
STATE = {}


def lock_inputs(trial):
    previous = credit.lock_inputs(credit.TRIAL)
    base = previous["base"]
    lock_file = trial/"uncapped_policy_lock.json"
    lock = native.read_json(lock_file)
    if (lock["slots"],lock["slot_s"],lock["recovery_slots"],lock["mass_unit_kg"]) != (100,.1,3,.0715):
        raise ValueError("训练锁的动作周期或质量单位不一致")
    if lock["slate_sha256"]!=base["catalogue"]["sha256"] or lock["model_lock_sha256"]!=base["model_lock"]["sha256"]:
        raise ValueError("动作目录或模型与旧策略不配对")
    checked(trial/lock["slate_file"],lock["slate_sha256"])
    experiment = checked(trial/lock["experiment_file"],lock["experiment_sha256"])
    contract = native.read_json(experiment)
    if (lock["gamma"],lock["gae_lambda"],lock["uncapped"],lock["total_budget_units"]) != (1.,1.,True,None):
        raise ValueError("冻结训练的折扣、信用分配或预算模式不一致")
    if contract["budget"]["prefix_limit"] is not None:
        raise ValueError("无累计预算策略不可带有分段限额")
    if native.read_json(REG)["background_seed"] in {v[0] for v in contract["background_splits"].values()}:
        raise ValueError("原生背景种子与训练或选型冲突")
    if (lock["reference"]["sha256"]!=previous["weights"]["lambda100"]["sha256"] or
            lock["reference"]["lock_sha256"]!=previous["policy_lock"]["sha256"]):
        raise ValueError("训练锁登记的对照与既有冻结参照不符")
    entry = lock["selected"]["uncapped"]
    if (entry["gae_lambda"],entry["uncapped"],entry["prefix_limit"],entry["feedback"]) != (1.,True,None,True):
        raise ValueError("冻结当前策略必须为 λ=1 且无累计限制")
    frozen = checked(trial/entry["file"],entry["sha256"])
    return dict(base=base,weights={"capped":previous["weights"]["lambda100"],
                                  "uncapped": dict(path=str(frozen),sha256=entry["sha256"],seed=entry["seed"])},
                previous_policy_lock=previous["policy_lock"],
                policy_lock=dict(path=str(lock_file),sha256=sha256(lock_file)),
                registration=dict(path=str(REG),sha256=sha256(REG)),
                experiment=dict(path=str(experiment),sha256=sha256(experiment)),
                sources=dict(**native.source_hashes(),**{"cli/taskc_long_uncapped_eval":sha256(Path(__file__)),
                                                      "cli/taskc_long_credit_eval":sha256(Path(credit.__file__))}))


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


def drive(engine, bg, spec, weights, policy):
    if np.shape(bg)!=(104*SLOT,6) or not np.isfinite(bg).all():
        raise ValueError("原生背景尺寸或数据错误")
    engine.reset()
    remaining = 80
    previous = previous2 = 0
    ids = np.empty(103,dtype=np.int32)
    delta = np.empty((103*SLOT,6))
    observed = bg[:SLOT]
    capacity_disabled = policy=="uncapped"
    for step in range(103):
        action = 0
        if step<100 and policy!="off":
            history = observed.reshape(100,10,6).mean(1)
            action = int(long_rl.decision(weights[policy],history,spec.actions,previous,previous2,
                                          None if capacity_disabled else remaining,step,100,feedback=True,
                                          uncapped=capacity_disabled)[0])
        native.check_command(spec.actions,spec.costs,action,previous,previous2,
                             int(spec.costs.max()) if capacity_disabled else remaining)
        wave = engine.step(spec.actions[action])
        if wave.shape!=(SLOT,6) or not np.isfinite(wave).all():
            raise ValueError("原生代理力无效")
        ids[step] = action
        delta[step*SLOT:(step+1)*SLOT] = wave
        observed = bg[(step+1)*SLOT:(step+2)*SLOT] + wave
        previous2,previous = previous,action
        if not capacity_disabled:
            remaining -= int(spec.costs[action])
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
    ids,delta = drive(w["engines"][model],bg,spec,w["weights"],policy)
    if policy=="off" and delta.any():
        raise ValueError("全关增量应等于零")
    off,increment = bg[SLOT:].sum(1),delta.sum(1)
    commands = []
    q = spec.actions[ids]
    blowing = np.maximum(q,0).sum(1)*.1
    suction = np.maximum(-q,0).sum(1)*.1
    np.testing.assert_allclose(blowing+suction,spec.costs[ids]*long_rl.MASS_UNIT,atol=1e-12,rtol=0)
    spent = 0
    for s,i in enumerate(ids):
        spent += int(spec.costs[i])
        commands.append(dict(episode=episode,model=model,policy=policy,slot=s,action_id=int(i),
                             action=spec.labels[i],mass_kg=int(spec.costs[i])*long_rl.MASS_UNIT,
                             cumulative_mass_kg=spent*long_rl.MASS_UNIT,
                             blowing_kg=blowing[s],suction_kg=suction[s],over_legacy_budget=spent>80,
                             **{f"J{j:02d}":v for j,v in enumerate(spec.actions[i],1)}))
    crossed = np.flatnonzero(spec.costs[ids].cumsum()>80)
    first_cross_s = round((int(crossed[0])+1)*.1, 4) if len(crossed) else None
    if policy!="uncapped" and len(crossed):
        raise ValueError("历史预算或全关对照超出 5.72 kg")
    scores = []
    for window,(lo,hi) in WINDOWS.items():
        cut = slice(lo*SLOT,hi*SLOT)
        actions = ids[lo:hi]
        off_slots = int((actions==0).sum())
        scores.append(dict(episode=episode,model=model,policy=policy,window=window,
                           **native.score(off[cut],increment[cut]),
                           mass_kg=int(spec.costs[actions].sum())*long_rl.MASS_UNIT,
                           blowing_kg=float(blowing[lo:hi].sum()),suction_kg=float(suction[lo:hi].sum()),
                           off_slots=off_slots,active_slots=len(actions)-off_slots,
                           off_fraction=off_slots/len(actions),
                           above_previous_budget_slots=int(np.count_nonzero((crossed>=lo)&(crossed<hi)&
                                                     (ids[crossed]!=0))),
                           first_cross_old_cap_s=first_cross_s if window=="full" else None))
    if episode==0 and policy in ("capped","uncapped"):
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
                    ("off_rms_N","controlled_rms_N","gain_N","gain_pct","mass_kg","blowing_kg","suction_kg","active_slots","off_slots","off_fraction","above_previous_budget_slots")})
            for (m,w,p),batch in groups.items()]
    for row in sums:
        episodes = groups[row["model"],row["window"],row["policy"]]
        crossing_times = [r["first_cross_old_cap_s"] for r in episodes if r["first_cross_old_cap_s"] is not None]
        row.update(episodes_exceeding_old_cap=len(crossing_times) if row["window"]=="full" else None,
                   mean_first_cross_old_cap_s=float(np.mean(crossing_times)) if crossing_times else None)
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
                ids,delta = drive(engine,saved["background"],spec,weights,policy)
                np.testing.assert_array_equal(ids,saved["ids"])
                checks.append(dict(model=model,policy=policy,device=device,decisions=100,steps=len(delta),
                                   **native.assert_agreement(saved["delta"],delta)))
    return checks


def figures(out,frozen):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    spec = native.load_policies(frozen["base"])
    fig,axes = plt.subplots(2,3,figsize=(14,6),sharex=True,layout="constrained")
    for k,model in enumerate(MODELS):
        for policy,color in zip(POLICIES,("#334e8c","#b44c28","#8e8e8e")):
            if policy=="off":
                ax = axes[k,0]
                ax.plot(t,bg,lw=.55,color=color,label="All off")
                continue
            with np.load(representative(out,model,policy),allow_pickle=False) as saved:
                bg = saved["background"][SLOT:].sum(1)/1000
                t = (np.arange(len(bg))+1)*DT
                force = bg + saved["delta"].sum(1)/1000
                ids = saved["ids"]
                slots = np.arange(len(ids)+1)*.1
                axes[k,0].plot(t,force,lw=.55,color=color,label=policy)
                rows,cols = np.nonzero(spec.actions[ids])
                signs = spec.actions[ids][rows,cols]>0
                for test,mark in ((signs,"^"),(~signs,"v")):
                    axes[k,1].scatter((rows[test]+.5)*.1,cols[test]+1,marker=mark,
                                      color=color,alpha=.65,s=15,label=policy if mark=="^" else None)
                axes[k,2].step(slots,np.r_[0,spec.costs[ids].cumsum()*.0715],where="post",label=policy,color=color)
        axes[k,2].axhline(5.72,color=".5",ls="--",lw=.8)
        for ax in axes[k]:
            ax.axvspan(10,10.3,color=".9",zorder=0)
            ax.grid(alpha=.2)
            ax.set_xlim(0,10.3)
        axes[k,0].set_ylabel(f"{model}\nTotal force (kN)")
        axes[k,1].set_ylabel("Jet (▲ blow, ▼ suction)")
        axes[k,1].set_yticks((1,6,12,18,24))
        axes[k,2].set_ylabel("Absolute mass (kg)")
    for ax in axes[1]:
        ax.set_xlabel("Time since first decision (s)")
    for ax in (axes[0,0],axes[0,2]):
        ax.legend()
    fig.savefig(out/"representative.png",dpi=150)
    plt.close(fig)


def report(out, summaries, paired, frozen, config):
    primary = [r for r in paired if (r["left"],r["right"])==("uncapped","capped")]
    lines = ["# Task C 无累计气量预算原生闭环", "",
             "正值表示无累计预算策略的去均值合力 RMS 更低。区间为 32 条配对背景逐条重采样的 95% 区间。",
             "", "| 模型 | 时窗 | 相对旧预算策略（N） | 95% 配对区间（N） | 胜/负/平 |",
             "|---|---|---:|---:|---:|"]
    for r in primary:
        lines.append(f"| {r['model']} | {r['window']} | {r['mean_diff_N']:+.1f} | "
                     f"[{r['low_N']:+.1f}, {r['high_N']:+.1f}] | {r['wins']}/{r['losses']}/{r['ties']} |")
    lines.extend(["","控制槽比率以 100 槽为分母。整窗 RMS 包含 300 ms 全关恢复。喷和吸分别按绝对质量统计。",
                  "", "| 模型 | 策略 | 整窗 RMS 降幅（N） | 喷气（kg） | 吸气（kg） | 控制槽全关占比 |",
                  "|---|---|---:|---:|---:|---:|"])
    for m in MODELS:
        for p in POLICIES:
            windows = {r["window"]:r for r in summaries if r["model"]==m and r["policy"]==p}
            r = windows["full"]
            off = (windows["first_half"]["mean_off_fraction"]+windows["second_half"]["mean_off_fraction"])/2
            lines.append(f"| {m} | {p} | {r['mean_gain_N']:.1f} | {r['mean_blowing_kg']:.3f} | "
                         f"{r['mean_suction_kg']:.3f} | {off:.1%} |")
    lines.extend(["", "训练使用截断响应核。原生代理每 0.1 ms 推进，并在下一槽读回该模型的真实预测力。"
                  "合成背景使用 1 ms 桶值持有。研究范围为既定 48 项动作及冻结代理。实际减振、长期流场与用气可行性待配对 CFD 验证。",
                  "", "[逐窗汇总](summary.csv) · [逐背景配对](paired_episodes.csv) · [逐槽喷口时序](commands.csv) · "
                  "[代表图](representative.png) · [复放收据](replay.json) · [完成收据](result.json)"])
    (out/"README.md").write_text("\n".join(lines)+"\n")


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
        figures(out,frozen)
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

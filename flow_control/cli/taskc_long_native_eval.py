"""原生 0.1 ms 的长回合闭环评分、整段模型核对与已冻结策略复放。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import groupby
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import torch

from flow_control.cli.taskb_deep24 import checked
from flow_control.cli.taskb_spatial24 import FLAGS, ROOT, save, table
from flow_control.cli.taskc_deep24 import FIT_ROWS, START, read_reference
from flow_control.rom.taskb_spatial24 import pack_commands
from flow_control.rom.taskb_ssnn_data import SOLVER_DT, sha256
from flow_control.taskc import deep24_feedback as old
from flow_control.taskc import long_background, long_native, long_rl
from flow_control.taskc.combo24_bank import SUM_TOL_N, ZONE_TOL_N

MODELS = ("attention64", "local")
POLICIES = ("feedback", "clock", "off", "random", "old_six", "fixed_j19")
GROUPS = ("synthetic", "historical")
SLOTS = {"synthetic": 100, "historical": 20}
COUNT = {"synthetic": 16, "historical": 1}
SEED, RANDOM_SEED, BOOTSTRAP_SEED = 30104, 30105, 30106
DT, SLOT, TAIL = SOLVER_DT, long_native.SLOT, long_rl.TAIL
SLOT_S = SLOT * DT
ORIGIN = 2.5
MODEL = ROOT/"artifacts/taskB_deep24_20261127_trial01/full"
SLATE_TRIAL = ROOT/"artifacts/taskC_combo24_gpu_20261127_trial01"
OLD_TRIAL = ROOT/"artifacts/taskC_deep24_feedback_20261127_trial01"
DEFAULT_TRIAL = ROOT/"artifacts/taskC_long_feedback_20261127_trial01"
TIE_N = 1e-7


def read_json(path):
    return json.loads(path.read_text())


def stamp():
    return datetime.now(timezone.utc).isoformat()


def frozen_inputs(trial):
    """Verify policy and catalogue identity before constructing any scoring background."""
    lockfile = trial/"policy_lock.json"
    lock = read_json(lockfile)
    original = read_json(SLATE_TRIAL/"policy_lock.json")["slate_sha256"]
    slate = checked(SLATE_TRIAL/"slate.json", original)
    checked(trial/"slate.json", original)
    if lock["sha256"]["slate.json"] != original:
        raise ValueError("训练动作表与既定 48 项目录不一致")
    training = checked(trial/"experiment.json", lock["sha256"]["experiment.json"])
    trained_model = read_json(training)["model_lock_sha256"]
    checked(MODEL/"model_lock.json", trained_model)
    legacy = read_json(OLD_TRIAL/"policy_lock.json")
    if legacy["chosen"]["feedback"]["seed"] != 43:
        raise ValueError("旧六口锁与原定反馈种子 43 不一致")
    oldfile = OLD_TRIAL/"feedback_s43.pt"
    checked(oldfile, legacy["weights_sha256"][oldfile.name])
    model_lock = read_json(MODEL/"model_lock.json")
    reference = checked(MODEL/"off_reference.csv", model_lock["off_sha256"])
    paths = dict(policy_lock=lockfile, training_contract=training, catalogue=slate,
                 catalogue_lock=SLATE_TRIAL/"policy_lock.json",
                 legacy_lock=OLD_TRIAL/"policy_lock.json", legacy_weight=oldfile,
                 model_lock=MODEL/"model_lock.json", reference=reference,
                 anchor=checked(MODEL/"anchor.pt", model_lock["anchor_sha256"]),
                 head=checked(MODEL/"attention64.pt", model_lock["heads"]["attention64"]["file_sha256"]))
    for mode in ("feedback", "clock"):
        entry = lock["selected"][mode]
        paths[mode] = checked(trial/entry["file"], entry["sha256"])
    if paths["feedback"].resolve() == paths["clock"].resolve():
        raise ValueError("反馈与仅时钟需要各自的冻结权重")
    return {name:dict(path=str(p.resolve()), sha256=sha256(p)) for name,p in paths.items()}


def source_hashes():
    names = ("cli/taskc_long_native_eval", "cli/taskc_deep24", "cli/taskb_deep24",
             "taskc/long_background", "taskc/long_native", "taskc/long_rl", "taskc/deep24_feedback",
             "taskc/combo24_gpu", "taskc/combo24_rl", "taskc/v3_rms", "rom/taskb_deep24",
             "rom/taskb_spatial_refine", "rom/taskb_spatial24", "rom/taskb_ssnn_memory")
    return {name:sha256(ROOT/f"flow_control/{name}.py") for name in names}


def prepare_backgrounds(out, inputs):
    # 0.6001 through 2.4000 for spectrum fit; 2.4001..2.5000 for historical prehistory.
    onset = round((ORIGIN-START)/DT)
    n = onset + (SLOTS["historical"]+TAIL)*SLOT
    trace = read_reference(Path(inputs["reference"]["path"]), n)
    if onset-SLOT != FIT_ROWS:
        raise ValueError("历史前史与拟合参考的时间边界错误")
    noise = long_background.backgrounds(trace[:FIT_ROWS], SEED, COUNT["synthetic"], SLOTS["synthetic"])
    history = trace[onset-SLOT:]
    np.save(out/"synthetic_backgrounds_1ms.npy", noise, allow_pickle=False)
    np.save(out/"historical_background_native.npy", history, allow_pickle=False)


@dataclass
class Policies:
    actions: np.ndarray
    labels: list
    groups: list
    costs: np.ndarray
    weights: dict
    legacy: old.Policy
    old_ids: np.ndarray
    fixed_ids: tuple


def load_policies(inputs):
    def path(name):
        item = inputs[name]
        return checked(Path(item["path"]), item["sha256"])
    slate = read_json(path("catalogue"))
    actions = np.array(slate["commands"], dtype=np.float64)
    if actions.shape != (48,24) or len(np.unique(actions,axis=0)) != len(actions):
        raise ValueError("冻结短名单尺寸或唯一性错误")
    def locate(a):
        matches = np.flatnonzero((actions == a).all(1))
        if len(matches) != 1:
            raise ValueError("既定对照的动作缺失")
        return int(matches[0])
    old_ids = np.array([locate(cmd) for cmd in pack_commands(old.catalog()[0])])
    jet = np.zeros(24)
    jet[18] = 1.43
    fixed = (locate(-jet), locate(jet), 0, 0, 0)
    legacy = old.Policy(np.zeros(6),np.ones(6))
    legacy.load_state_dict(torch.load(path("legacy_weight"), map_location="cpu", weights_only=True))
    weights = {}
    for mode in ("feedback","clock"):
        with np.load(path(mode), allow_pickle=False) as saved:
            weights[mode] = dict(saved)
        if bool(weights[mode]["feedback"]) != (mode=="feedback"):
            raise ValueError("冻结权重的观测模式错误")
    return Policies(actions,slate["labels"],slate["groups"],long_rl.units(actions),weights,
                    legacy.eval(),old_ids,fixed)


class Controller:
    def __init__(self, spec, policy, slots, group, episode):
        self.spec, self.policy, self.slots = spec, policy, slots
        self.rng = np.random.default_rng(np.random.SeedSequence([RANDOM_SEED,GROUPS.index(group),episode]))
        self.before = self.first = None

    @torch.inference_mode()
    def __call__(self, history, previous, previous2, remaining, step):
        spec, mode = self.spec, self.policy
        if mode == "off" or step >= self.slots:
            return 0
        if mode in ("clock","feedback"):
            observed = history.reshape(100,10,6).mean(axis=1)
            idx = long_rl.decision(spec.weights[mode],observed[None],spec.actions,previous,previous2,
                                   remaining,step,self.slots,feedback=mode=="feedback")
            return int(idx[0])
        if mode == "random":
            idx = long_rl.random_decision(spec.actions,spec.groups,previous,previous2,remaining,self.rng.random())
            return int(idx[0])
        if mode == "fixed_j19":
            return spec.fixed_ids[step%5]
        if mode != "old_six":
            raise ValueError(f"未知策略 {mode}")
        phase = step%5
        if phase == 0:
            self.before = old.tensor(old.binned(history)[None])
            self.first = spec.legacy.logits(self.before).argmax(1)
            return int(spec.old_ids[self.first.item()])
        if phase == 1:
            observed = old.tensor(old.binned(history)[None])
            second = spec.legacy.logits(self.before,observed,self.first).argmax(1)
            return int(spec.old_ids[second.item()])
        return 0


def check_command(actions, costs, index, previous, previous2, remaining):
    if not (0 <= index < len(actions)) or costs[index] > remaining:
        raise ValueError("策略输出超出动作表或剩余气量")
    q = actions[index]
    if np.any((q != 0) & (q == actions[previous]) & (q == actions[previous2])):
        raise ValueError("同口同流量连续超过两槽")


def closed_loop(engine, background, slots, choose, actions, costs):
    """The controller receives just the last completed slot, before the new one is advanced."""
    bg = np.asarray(background,dtype=np.float64)
    if bg.shape != ((1+slots+TAIL)*SLOT,6) or not np.isfinite(bg).all():
        raise ValueError("原生背景长度或通道无效")
    delta = np.empty(((slots+TAIL)*SLOT,6),dtype=float)
    ids = np.empty(slots+TAIL,dtype=np.int32)
    previous = previous2 = 0
    remaining = long_rl.budget_units(slots)
    history = bg[:SLOT].copy()
    engine.reset()
    for s in range(slots+TAIL):
        index = choose(history,previous,previous2,remaining,s) if s<slots else 0
        check_command(actions,costs,index,previous,previous2,remaining)
        increment = engine.step(actions[index])
        if increment.shape != (SLOT,6) or not np.isfinite(increment).all():
            raise ValueError("原生模型回传无效")
        ids[s] = index
        delta[s*SLOT:(s+1)*SLOT] = increment
        history = bg[(s+1)*SLOT:(s+2)*SLOT] + increment
        previous2, previous = previous,index
        remaining -= int(costs[index])
    return ids, delta


def score(off, delta):
    a = float(np.std(off,dtype=np.float64))
    b = float(np.std(off+delta,dtype=np.float64))
    if not (a > 0 and np.isfinite(b)):
        raise ValueError("评分背景或合力无效")
    return dict(off_rms_N=a, controlled_rms_N=b, gain_N=a-b, gain_pct=100*(a-b)/a)


def pulse_stats(commands):
    lengths = Counter()
    for col in commands.T:
        for flow, run in groupby(col):
            if flow:
                lengths[sum(1 for _ in run)] += 1
    return lengths


def action_stats(ids, spec):
    q = spec.actions[ids]
    cost = spec.costs[ids]
    exhausted = np.flatnonzero(cost.cumsum() == long_rl.budget_units(len(ids)))
    lengths = pulse_stats(q)
    longest_off = max((sum(1 for _ in run) for off,run in groupby(ids==0) if off),default=0)
    return dict(mass_kg=float(cost.sum()*long_rl.MASS_UNIT), off_slots=int((ids==0).sum()),
                switches=int(np.count_nonzero(np.diff(ids))), longest_off_slots=longest_off,
                max_port_hold_slots=max(lengths,default=0), one_slot_pulses=lengths[1],
                two_slot_pulses=lengths[2], budget_exhaustion_s=round((int(exhausted[0])+1)*SLOT_S,4)
                if len(exhausted) else None)


def load_background(out, group, episode):
    if group == "synthetic":
        noise = np.load(out/"synthetic_backgrounds_1ms.npy",mmap_mode="r")
        return np.repeat(noise[episode].astype(np.float64), 10, axis=0)
    return np.load(out/"historical_background_native.npy",mmap_mode="r")


def rep_path(out, group, model):
    return out/f"feedback_{group}_000_{model}.npz"


def segments(slots):
    for start in range(0,slots,20):
        yield "control",start,min(start+20,slots)
    yield "recovery",slots,slots+TAIL


# Each process reuses frozen networks and interpolation caches. reset() is per trajectory.
_worker = {}


def init_worker(out, inputs, device):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _worker.update(out=out, inputs=inputs, device=device, engines={}, spec=load_policies(inputs))


def evaluate_one(key):
    group, episode, model, policy = key
    w = _worker
    slots = SLOTS[group]
    bg = load_background(w["out"],group,episode)
    if model not in w["engines"]:
        w["engines"][model] = long_native.NativeRollout(MODEL,w["device"],model)
    spec = w["spec"]
    ids,delta = closed_loop(w["engines"][model],bg,slots,Controller(spec,policy,slots,group,episode),
                            spec.actions,spec.costs)
    if policy=="off" and np.any(delta):
        raise ValueError("全关原生模型出现非零增量")
    off, d = bg[SLOT:].sum(1,dtype=np.float64),delta.sum(1,dtype=np.float64)
    base = dict(group=group,episode=episode,origin_s=ORIGIN if group=="historical" else None,model=model,policy=policy)
    row = dict(**base,**score(off,d),**action_stats(ids[:slots],spec),worker_pid=os.getpid(),
               device=w["device"] if model=="attention64" else "cpu")
    block = []
    for phase,lo,hi in segments(slots):
        cut = slice(lo*SLOT,hi*SLOT)
        block.append(dict(**base,phase=phase,start_s=lo*SLOT_S,end_s=hi*SLOT_S,**score(off[cut],d[cut]),
                          mass_kg=float(spec.costs[ids[lo:hi]].sum()*long_rl.MASS_UNIT)))
    if episode==0 and policy=="feedback":
        np.savez_compressed(rep_path(w["out"],group,model), prehistory=bg[:SLOT], background=bg[SLOT:],
                            delta=delta, actions=spec.actions[ids], ids=ids, native_dt_s=DT,
                            slot_ticks=SLOT, control_slots=slots)
    return row,block,ids,d if policy=="feedback" and group=="synthetic" else None


def win_counts(values):
    values = np.asarray(values)
    return dict(wins=int((values>TIE_N).sum()), losses=int((values<-TIE_N).sum()),
                ties=int((abs(values)<=TIE_N).sum()))


def summarize(rows, blocks):
    def collect(records, fields, metrics):
        groups = defaultdict(list)
        for row in records:
            groups[tuple(row[k] for k in fields)].append(row)
        return [dict(zip(fields,key),episodes=len(members),**win_counts([r["gain_N"] for r in members]),
                     **{f"mean_{k}":float(np.mean([r[k] for r in members])) for k in metrics})
                for key,members in groups.items()]
    keys = ("group","model","policy")
    scores = ("off_rms_N","controlled_rms_N","gain_N","gain_pct","mass_kg")
    summary = collect(rows,keys,(*scores,"off_slots","switches","longest_off_slots",
                                 "max_port_hold_slots","one_slot_pulses","two_slot_pulses"))
    for row in summary:
        times = [r["budget_exhaustion_s"] for r in rows if all(r[k]==row[k] for k in keys)
                 and r["budget_exhaustion_s"] is not None]
        row.update(budget_exhausted_episodes=len(times),mean_exhaustion_s=np.mean(times) if times else None)
    blocks = collect(blocks,(*keys,"phase","start_s","end_s"),scores)
    return summary,blocks


def paired_stats(rows):
    n = len(rows)
    gains = np.array([[r["diff_N"],r["diff_pp"]] for r in rows])
    bounds = [[None,None],[None,None]]
    if n>1:
        indices = np.random.default_rng(BOOTSTRAP_SEED).integers(n,size=(10000,n))
        bounds = np.quantile(gains[indices].mean(1),[.025,.975],axis=0)
    return dict(episodes=n,mean_diff_N=gains[:,0].mean(),mean_diff_pp=gains[:,1].mean(),
                low_N=bounds[0][0],high_N=bounds[1][0],low_pp=bounds[0][1],high_pp=bounds[1][1],
                **win_counts(gains[:,0]))


def comparisons(rows):
    index = {(r["group"],r["episode"],r["model"],r["policy"]):r for r in rows}
    pairs,summary = [],[]
    for group in GROUPS:
        for model in MODELS:
            for baseline in POLICIES[1:]:
                group_pairs = []
                for i in range(COUNT[group]):
                    f = index[group,i,model,"feedback"]
                    b = index[group,i,model,baseline]
                    group_pairs.append(dict(group=group,episode=i,model=model,baseline=baseline,origin_s=f["origin_s"],
                                            diff_N=f["gain_N"]-b["gain_N"],diff_pp=f["gain_pct"]-b["gain_pct"]))
                pairs.extend(group_pairs)
                summary.append(dict(group=group,model=model,baseline=baseline,**paired_stats(group_pairs)))
    return pairs,summary


def timing_pairs(off, delta, model, masses):
    """Exhaust the directed command-background swaps, keeping each saved increment fixed."""
    n = len(off)
    if n<2 or off.shape != delta.shape or len(masses)!=n:
        raise ValueError("错配复算需要同尺寸的全关背景和合力增量及至少两条轨迹")
    pairs, by_episode = [],[]
    for i,(bg,matched) in enumerate(zip(off,delta)):
        observed = score(bg,matched)
        swapped = [score(bg,d) for d in delta]
        for j,row in enumerate(swapped):
            pairs.append(dict(model=model,background_episode=i,command_episode=j,matched=i==j,
                              mass_kg=masses[j],**row))
        alternate = np.array([[r["gain_N"],r["gain_pct"]] for j,r in enumerate(swapped) if i!=j])
        mean_n,mean_pct = alternate.mean(0)
        by_episode.append(dict(model=model,episode=i,matched_gain_N=observed["gain_N"],
                               matched_gain_pct=observed["gain_pct"],mean_mismatched_gain_N=mean_n,
                               mean_mismatched_gain_pct=mean_pct,diff_N=observed["gain_N"]-mean_n,
                               diff_pp=observed["gain_pct"]-mean_pct))
    return pairs,by_episode


def timing_analysis(out, results):
    n = COUNT["synthetic"]
    off = np.stack([load_background(out,"synthetic",i)[SLOT:].sum(1) for i in range(n)])
    arrays,pairs,by_episode,summary = {},[],[],[]
    for model in MODELS:
        selected = [results["synthetic",i,model,"feedback"] for i in range(n)]
        masses = [r[0]["mass_kg"] for r in selected]
        delta = arrays[model] = np.stack([r[3] for r in selected])
        p,b = timing_pairs(off,delta,model,masses)
        np.testing.assert_allclose([r["matched_gain_N"] for r in b],
                                   [r[0]["gain_N"] for r in selected],atol=1e-9,rtol=0)
        pairs.extend(p)
        by_episode.extend(b)
        summary.append(dict(model=model,swapped_pairs=n*(n-1),**paired_stats(b),
                            mean_matched_gain_N=np.mean([r["matched_gain_N"] for r in b]),
                            mean_mismatched_gain_N=np.mean([r["mean_mismatched_gain_N"] for r in b])))
    np.savez_compressed(out/"synthetic_feedback_total_native.npz",off=off,**arrays)
    table(out/"timing_pairs.csv",pairs)
    table(out/"timing_by_episode.csv",by_episode)
    table(out/"timing_summary.csv",summary)


def command_rows(results, spec):
    for row,_,ids,_ in results.values():
        remaining = long_rl.budget_units(SLOTS[row["group"]])
        previous = 0
        for s,j in enumerate(ids):
            q = spec.actions[j]
            remaining -= int(spec.costs[j])
            yield dict(**{k:row[k] for k in ("group","episode","origin_s","model","policy")},
                       phase="control" if s<SLOTS[row["group"]] else "recovery",
                       slot=s,start_s=round(s*SLOT_S,4),end_s=round((s+1)*SLOT_S,4),
                       action_id=int(j),label=spec.labels[j],action_group=spec.groups[j],changed=bool(s and j!=previous),
                       mass_kg=spec.costs[j]*long_rl.MASS_UNIT,remaining_kg=remaining*long_rl.MASS_UNIT,
                       **{f"J{i:02d}":x for i,x in enumerate(q,1)})
            previous = j


def assert_agreement(recorded, recomputed):
    err = recorded - recomputed
    zone = float(np.max(abs(err)))
    total = float(np.max(abs(err.sum(1))))
    if zone>ZONE_TOL_N or total>SUM_TOL_N:
        raise ValueError(f"原生力数值核对失败，六区最大 {zone:g} N，合力最大 {total:g} N")
    return dict(zone_max_N=zone,total_max_N=total,zone_rmse_N=float(np.sqrt((err**2).mean())),
                total_rmse_N=float(np.sqrt((err.sum(1)**2).mean())))


def full_check(out, device):
    rows = []
    for model in MODELS:
        with np.load(rep_path(out,"synthetic",model),allow_pickle=False) as r:
            commands_native = np.repeat(r["actions"],SLOT,axis=0)
            use = device if model=="attention64" else "cpu"
            full = long_native.predict_full(MODEL,use,model,commands_native)
            off = r["background"].sum(1)
            difference = score(off,r["delta"].sum(1))["gain_N"]-score(off,full.sum(1))["gain_N"]
            rows.append(dict(model=model,group="synthetic",episode=0,native_steps=len(full),device=use,
                             **assert_agreement(r["delta"],full),gain_difference_N=difference))
    table(out/"whole_model_check.csv",rows)


def replay(out, group, model, device):
    receipt = read_json(out/"frozen_inputs.json")
    for name,item in receipt["inputs"].items():
        if name!="reference":
            checked(Path(item["path"]),item["sha256"])
    for name,digest in receipt["sources"].items():
        checked(ROOT/f"flow_control/{name}.py",digest)
    final = read_json(out/"result.json")
    path = rep_path(out,group,model)
    checked(path,final["sha256"][path.name])
    spec = load_policies(receipt["inputs"])
    slots = SLOTS[group]
    with np.load(path,allow_pickle=False) as r:
        bg = np.concatenate((r["prehistory"],r["background"]))
        engine = long_native.NativeRollout(MODEL,device,model)
        ids,delta = closed_loop(engine,bg,slots,Controller(spec,"feedback",slots,group,0),spec.actions,spec.costs)
        np.testing.assert_array_equal(ids,r["ids"])
        return dict(group=group,model=model,device=device,decisions=slots,native_steps=len(delta),
                    **assert_agreement(r["delta"],delta),**score(r["background"].sum(1),delta.sum(1)))


def figures(out,spec):
    from matplotlib import use
    use("Agg")
    import matplotlib.pyplot as plt

    for group in GROUPS:
        fig,axes = plt.subplots(3,1,figsize=(12,7),sharex=True,layout="constrained",
                                gridspec_kw=dict(height_ratios=[3,2,1]))
        for m,color in zip(MODELS,("#006b79","#9e4226")):
            with np.load(rep_path(out,group,m),allow_pickle=False) as r:
                off = r["background"].sum(1)/1000.
                delta = r["delta"].sum(1)/1000.
                x = (np.arange(len(off))+1)*DT
                indices = r["ids"]
                direction = r["actions"]
                edges = np.arange(len(direction)+1)*SLOT_S
                mass = spec.costs[indices]*long_rl.MASS_UNIT
                if m==MODELS[0]:
                    axes[0].plot(x,off,lw=.65,color=".6",label="All off")
                axes[0].plot(x,off+delta,lw=.65,color=color,label=m)
                row,col = np.nonzero(direction)
                sign = direction[row,col]>0
                for mask,marker in ((sign,"^"),(~sign,"v")):
                    axes[1].scatter(edges[row[mask]]+.5*SLOT_S,col[mask]+1,s=14,marker=marker,
                                    alpha=.6,facecolors=color if m==MODELS[0] else "none",edgecolors=color)
                axes[2].step(edges,np.r_[0,mass.cumsum()],where="post",color=color,lw=1.1,label=m)
        end = SLOTS[group]*SLOT_S
        for ax in axes:
            ax.axvspan(end,end+TAIL*SLOT_S,color=".91",zorder=0)
            ax.set_xlim(0,end+TAIL*SLOT_S)
            ax.grid(alpha=.2)
        axes[0].legend(loc="upper right",ncols=3)
        axes[0].set_ylabel("Six-zone total (kN)")
        axes[1].set_ylabel("Jet (up blow, down suction)")
        axes[1].set_yticks([1,6,12,18,24])
        axes[2].set_ylabel("Gas (kg)")
        axes[2].set_xlabel("Time since first decision (s)")
        fig.savefig(out/f"feedback_{group}.png",dpi=150)
        plt.close(fig)


def evaluate_all(out, inputs, devices, workers):
    results = {}
    keys = [(g,i,m,p) for g in GROUPS for i in range(COUNT[g]) for m in MODELS for p in POLICIES]
    pools = {}
    assignments = (*devices,"cpu") if "cpu" not in devices else ("cpu",)
    context = mp.get_context("spawn")
    try:
        for d in assignments:
            pools[d] = ProcessPoolExecutor(workers,mp_context=context,initializer=init_worker,
                                           initargs=(out,inputs,d))
        jobs = {}
        gpu_task = 0
        for k in keys:
            if k[2]=="attention64":
                device = devices[gpu_task%len(devices)]
                gpu_task += 1
            else:
                device = "cpu"
            jobs[pools[device].submit(evaluate_one,k)] = k
        for done,job in enumerate(as_completed(jobs),1):
            results[jobs[job]] = job.result()
            if done%12==0 or done==len(keys):
                print(f"{stamp()} 原生轨迹 {done}/{len(keys)}",flush=True)
    finally:
        for pool in pools.values():
            pool.shutdown(wait=True,cancel_futures=True)
    for group in GROUPS:
        for i in range(COUNT[group]):
            for p in ("clock","off","random","fixed_j19"):
                np.testing.assert_array_equal(results[group,i,MODELS[0],p][2],results[group,i,MODELS[1],p][2])
    return {k:results[k] for k in keys}


def write_readme(out):
    (out/"README.md").write_text("""# Task C 原生闭环验收

策略每 100 ms 决策一次。预测器以 0.1 ms 推进 1000 步，并把上槽的六区力交给下一次决策。力的历史以 10 ms 桶均值输入反馈策略。代理状态连续贯穿决策与恢复段。合成背景的 1 ms 均值各持有 10 个原生样点。历史全关背景保留原始 0.1 ms 分辨率，取 2.5 s 起点和 100 ms 前史。

整窗评分包含 300 ms 强制全关恢复，以全关六区合力去均值 RMS 减受控 RMS 为减振量。正值表示减振。2 秒分段及恢复段分别用本段均值。每 100 槽预算 5.72 kg，20 槽预算 1.144 kg。逐槽表把恢复时段单独标记。气量按流量绝对值积分，动作切换统计仅含相邻控制槽。耗尽时刻是首次用完预算的槽末。

旧六口策略每五槽用前两槽重新闭环决策，读取上一周期至当下的实时预测力，再全关三槽。固定 J19 每五槽先吸后吹，各使用 1.43 kg/s，随后全关三槽。分类随机按当前合法集合抽取，各模型使用相同的随机数。合成逐配对区间为 10,000 次轨迹 bootstrap 的 2.5% 与 97.5% 分位数。错配区间对每条背景和该背景的 15 个错配均值之差重采样，命令供体库固定。

历史窗属于同一条已公开的全关母轨迹。受控力由冻结加性代理计算。1 ms 背景保持近似、同一母轨迹阶段之间的依赖和代理的控制响应误差限制结论的外推。宽注意力模型的正负同槽作用使用两支独立增量相加。全过程新增 CFD 为零，工程标志均为 false。

- [逐轨迹分数、气量和动作统计](rollouts.csv)
- [按工况和策略汇总](summary.csv)
- [逐槽命令](commands.csv)
- [2 秒分段逐轨迹](blocks.csv)和[分段汇总](block_summary.csv)
- [相同背景逐一配对](paired_episodes.csv)和[区间与胜负](paired_summary.csv)
- [错配时序全矩阵](timing_pairs.csv)、[逐背景结果](timing_by_episode.csv)和[汇总](timing_summary.csv)
- [整段模型数值检查](whole_model_check.csv)
- [合成第 0 条代表图](feedback_synthetic.png)和[历史 2 秒代表图](feedback_historical.png)
- [冻结输入及配置](frozen_inputs.json)和[完成收据](result.json)

在项目根目录下用原生评分模块复放已存第 0 条轨迹。按需切换 `--replay historical` 或 `--model local --device cpu`。

```bash
PYTHONPATH=/tmp/taskb_v3_20261125_cupy OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
  /home/ybc/.conda/envs/ccm/bin/python -m flow_control.cli.taskc_long_native_eval --replay synthetic --model attention64 --device cuda:0
```
""")


def run(trial, out, devices, workers):
    inputs = frozen_inputs(trial)
    spec = load_policies(inputs)
    sources = source_hashes()
    out.mkdir(parents=False,exist_ok=False)
    try:
        save(out/"frozen_inputs.json",dict(created_utc=stamp(),inputs=inputs,sources=sources,
             models=MODELS,policies=POLICIES,devices=devices,workers_per_device=workers,
             native_dt_s=DT,slot_steps=SLOT,history_steps=SLOT,recovery_steps=TAIL*SLOT,
             slots=SLOTS,episodes=COUNT,max_hold_slots=2,
             budget_kg={g:long_rl.budget_units(s)*long_rl.MASS_UNIT for g,s in SLOTS.items()},
             synthetic_seed=SEED,synthetic_bin_s=.001,synthetic_background="hold each bin for 10 native samples",
             historical_origin_s=ORIGIN,historical_target_end_s=4.8,
             random_seed=RANDOM_SEED,bootstrap_seed=BOOTSTRAP_SEED,bootstrap_draws=10000,
             representative_episode=0,timing_permutations="all i != j, fixed donor trajectory and command",
             zone_tolerance_N=ZONE_TOL_N,total_tolerance_N=SUM_TOL_N,cfd_steps=0,sealed_read=False,**FLAGS))
        prepare_backgrounds(out,inputs)
        results = evaluate_all(out,inputs,devices,workers)
        rows = [v[0] for v in results.values()]
        blocks = [b for v in results.values() for b in v[1]]
        summary,block_summary = summarize(rows,blocks)
        pairs,paired_summary = comparisons(rows)
        for name,data in (("rollouts",rows),("summary",summary),("blocks",blocks),
                          ("block_summary",block_summary),("commands",list(command_rows(results,spec))),
                          ("paired_episodes",pairs),("paired_summary",paired_summary)):
            table(out/f"{name}.csv",data)
        timing_analysis(out,results)
        print(f"{stamp()} 开始整段模型核对",flush=True)
        torch.set_num_threads(1)
        full_check(out,devices[0])
        figures(out,spec)
        write_readme(out)
        for item in inputs.values():
            checked(Path(item["path"]),item["sha256"])
        if sources != source_hashes():
            raise ValueError("原生验收代码在运行期间发生变化")
        saved = {p.name:sha256(p) for p in sorted(out.iterdir()) if p.is_file()}
        tmp = out/"result.tmp"
        save(tmp,dict(status="COMPLETED_NATIVE_PROXY",completed_utc=stamp(),rollouts=len(rows),sha256=saved,
                      cfd_steps=0,sealed_read=False,**FLAGS))
        tmp.replace(out/"result.json")
        print(f"{stamp()} {out/'result.json'}",flush=True)
    except KeyboardInterrupt:
        save(out/"stopped.json",dict(status="INTERRUPTED",automatic_resume=False,created_utc=stamp()))
        raise
    except Exception as exc:
        save(out/"failure.json",dict(status="FAILED",exception=repr(exc),created_utc=stamp()))
        raise


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trial",type=Path,default=DEFAULT_TRIAL)
    p.add_argument("--out",type=Path,help="默认写入 trial/native，评分目录须为新目录")
    p.add_argument("--devices",nargs="+",default=["cuda:0","cuda:1"])
    p.add_argument("--workers",type=int,default=6,help="每张 GPU 及 CPU 的进程数")
    p.add_argument("--replay",choices=GROUPS)
    p.add_argument("--model",choices=MODELS,default=MODELS[0])
    p.add_argument("--device",default="cuda:0",help="复放设备")
    args = p.parse_args(argv)
    trial = args.trial.resolve()
    out = (args.out or trial/"native").resolve()
    if args.replay:
        torch.set_num_threads(1)
        use = args.device if args.model==MODELS[0] else "cpu"
        print(json.dumps(replay(out,args.replay,args.model,use),ensure_ascii=False,indent=2))
        return 0
    devices = tuple(args.devices)
    if (not len(devices)==len(set(devices)) or args.workers < 1 or ("cpu" in devices and devices!=("cpu",))
            or any(d!="cpu" and not (d.startswith("cuda:") and d[5:].isdigit()) for d in devices)):
        p.error("设备须为独立的 cuda:N 或仅 cpu，进程数须为正")
    for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    run(trial,out,devices,args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

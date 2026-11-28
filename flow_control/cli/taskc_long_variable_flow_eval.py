"""配对复核两组冻结策略在 0.1 ms 原生代理上的连续流量与不限时离散效果。"""
from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import groupby
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import torch

from flow_control.cli import taskc_long_uncapped_eval as prior
from flow_control.cli import taskc_long_native_eval as native
from flow_control.cli.taskb_deep24 import checked
from flow_control.cli.taskb_spatial24 import FLAGS, ROOT, save, table
from flow_control.rom.taskb_ssnn_data import sha256
from flow_control.taskc import long_background, long_native, variable_flow_bank

TRIAL = ROOT/"artifacts/taskC_long_variable_flow_20261127_trial01"
REG = TRIAL.with_name(TRIAL.name+"_preregistered.json")
POLICIES = ("continuous","discrete","old_two_slot","off")

MODELS = native.MODELS
WINDOWS = {"full":(0,103), "first_half":(0,50), "second_half":(50,100), "recovery":(100,103)}
COMPARISONS = (("continuous","discrete"),("continuous","old_two_slot"),("discrete","old_two_slot"),
               ("continuous","off"),("discrete","off"),("old_two_slot","off"))
SLOT, DT = native.SLOT,native.DT
STATE = {}


def lock_inputs(trial):
    previous = prior.lock_inputs(prior.TRIAL)
    locked = trial/"variable_flow_policy_lock.json"
    lock = native.read_json(locked)
    base = previous["base"]
    from flow_control.taskc import variable_flow_rl

    # Training handoff is verified here before constructing final backgrounds.
    experiment = checked(trial/lock.get("experiment_file","experiment.json"),lock["experiment_sha256"])
    contract = native.read_json(experiment)
    if (contract["slots"],contract["slot_s"],contract["recovery_slots"],contract["native_dt_s"]) != (100,.1,3,DT):
        raise ValueError("训练与原生复核时间定义不一致")
    if (contract["gamma"],contract["gae_lambda"],contract["hold_slot_limit"],
            contract["accumulated_mass_limit_kg"],contract["mass_penalty"],contract["off_route"]) != (1.,1.,None,None,0.,0):
        raise ValueError("训练锁没有登记约定的无限时无累计预算模式")
    if contract["single_flow_kg_s"]!=[-1.43,1.43] or contract["model_lock_sha256"]!=base["model_lock"]["sha256"]:
        raise ValueError("训练模型或瞬时流量范围不一致")
    if contract["old_policy"]["sha256"]!=previous["weights"]["uncapped"]["sha256"]:
        raise ValueError("训练登记的旧策略与历史冻住的基准不一致")
    if native.read_json(REG)["background_seed"] in {v[0] for v in contract["background_splits"].values()}:
        raise ValueError("独立复核背景种子与训练或选型冲突")
    catalogue = checked(trial/lock.get("catalogue_file","catalogue.json"),lock["catalogue_sha256"])
    profiles_receipt = trial/"profile_build.json"
    profiles_meta = native.read_json(profiles_receipt)
    if profiles_meta["catalogue_sha256"]!=sha256(catalogue):
        raise ValueError("近似响应库和冻结动作表不一致")
    profiles = checked(trial/"hold_profiles.npz",profiles_meta["archive_sha256"])
    training_file = checked(trial/"training_contract.json",lock["training_contract_sha256"])
    if native.read_json(training_file)["profiles_sha256"]!=profiles_meta["archive_sha256"]:
        raise ValueError("冻结训练未使用登记的近似响应库")
    trained_audit = checked(trial/"proxy_native_audit.csv",lock["proxy_audit_sha256"])
    selected = lock["selected"]
    weights = {"old_two_slot":previous["weights"]["uncapped"]}
    for policy in POLICIES[:2]:
        item = selected[policy]
        if item["mode"]!=policy:
            raise ValueError("权重模式与锁中策略不一致")
        file = checked(trial/item["file"],item["sha256"])
        weights[policy] = dict(path=str(file),sha256=item["sha256"],seed=item["seed"],
                               selection_mean_N=item["selection_mean_N"])
    return dict(base=base,weights=weights,previous_policy_lock=previous["policy_lock"],
                policy_lock=dict(path=str(locked),sha256=sha256(locked)),
                registration=dict(path=str(REG),sha256=sha256(REG)),
                experiment=dict(path=str(experiment),sha256=sha256(experiment)),
                catalogue=dict(path=str(catalogue),sha256=sha256(catalogue)),
                profiles=dict(path=str(profiles),sha256=profiles_meta["archive_sha256"]),
                profiles_receipt=dict(path=str(profiles_receipt),sha256=sha256(profiles_receipt)),
                training_contract=dict(path=str(training_file),sha256=sha256(training_file)),
                training_proxy_audit=dict(path=str(trained_audit),sha256=sha256(trained_audit)),
                sources=dict(**native.source_hashes(),**{"cli/taskc_long_variable_flow_eval":sha256(Path(__file__)),
                                                        "taskc/variable_flow_rl":sha256(Path(variable_flow_rl.__file__)),
                                                        "taskc/variable_flow_bank":sha256(Path(variable_flow_bank.__file__))}))


def init(out, frozen, device):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spec = native.load_policies(frozen["base"])
    weights = {}
    for policy,entry in frozen["weights"].items():
        with np.load(checked(Path(entry["path"]),entry["sha256"]),allow_pickle=False) as data:
            weights[policy] = dict(data)
    catalogue = load_catalogue(frozen,spec)
    STATE.update(out=out,spec=spec,catalogue=catalogue,weights=weights,device=device,engines={},
                 backgrounds=np.load(out/"backgrounds_1ms.npy",mmap_mode="r"))


def load_catalogue(frozen,spec):
    asset = frozen["catalogue"]
    raw = native.read_json(checked(Path(asset["path"]),asset["sha256"]))
    commands = np.asarray(raw["commands"],dtype=float)
    original_pairs = spec.actions[(spec.actions!=0).sum(1)==2]
    if commands.ndim!=2 or commands.shape[1]!=24 or not np.isfinite(commands).all() or commands[0].any():
        raise ValueError("冻结流量动作表不符")
    np.testing.assert_array_equal(commands[1:25],1.43*np.eye(24))
    np.testing.assert_array_equal(commands[25:],original_pairs)
    return commands


def validate_command(q, actions, policy):
    q = np.asarray(q,dtype=np.float64)
    if q.shape!=(24,) or not np.isfinite(q).all() or np.max(abs(q))>1.43:
        raise ValueError("原生动作必须为限幅范围内的有限 24 维流量")
    active = np.count_nonzero(q)
    if active>1 and not np.any(np.all(actions==q,axis=1)):
        raise ValueError("双口命令必须来自原冻结目录")
    if active==1 and policy=="discrete" and not np.isclose(np.max(abs(q)),[.715,1.43],rtol=0,atol=1e-7).any():
        raise ValueError("不限时离散对照的单口命令必须在原档位")
    return q


def drive(engine, bg, spec, weights, policy, catalogue=None):
    if np.shape(bg)!=(104*SLOT,6) or not np.isfinite(bg).all():
        raise ValueError("原生背景尺寸或数据错误")
    if policy=="old_two_slot":
        ids,delta = prior.drive(engine,bg,spec,{"uncapped":weights[policy]},"uncapped")
        return spec.actions[ids],delta
    from flow_control.taskc import variable_flow_rl

    engine.reset()
    route = flow = 0
    commands = np.zeros((103,24))
    delta = np.empty((103*SLOT,6))
    observed = bg[:SLOT]
    for step in range(103):
        if step<100 and policy!="off":
            history = observed.reshape(100,10,6).mean(1)
            route,flow = variable_flow_rl.decision(weights[policy],history,route,flow,step,slots=100)
            q = variable_flow_rl.command(catalogue,route,flow)
            commands[step] = validate_command(q,spec.actions,policy)
        wave = engine.step(commands[step])
        if wave.shape!=(SLOT,6) or not np.isfinite(wave).all():
            raise ValueError("原生代理力无效")
        delta[step*SLOT:(step+1)*SLOT] = wave
        observed = bg[(step+1)*SLOT:(step+2)*SLOT] + wave
    if policy=="off" and delta.any():
        raise ValueError("全关必须保持零增量")
    return commands,delta


def flow_stats(q):
    levels = np.abs(q)
    active = (levels!=0).any(1)
    single = (levels!=0).sum(1)==1
    ordered = np.maximum(levels.max(1),0)
    nominal = np.isclose(ordered,.715,rtol=0,atol=1e-7) | np.isclose(ordered,1.43,rtol=0,atol=1e-7)
    holds = native.pulse_stats(q)
    port_holds = [max((sum(1 for _ in run) for flow,run in groupby(col) if flow!=0),default=0) for col in q.T]
    port_active = [max((sum(1 for _ in run) for on,run in groupby(col!=0) if on),default=0) for col in q.T]
    return dict(blowing_kg=float(np.maximum(q,0).sum()*.1),suction_kg=float(np.maximum(-q,0).sum()*.1),
                active_slots=int(active.sum()),off_slots=int((~active).sum()),off_fraction=float((~active).mean()),
                single_slots=int(single.sum()),intermediate_slots=int((single&~nominal).sum()),
                max_same_level_slots=max(holds,default=0),long_holds=sum(n for size,n in holds.items() if size>2),
                port_max_same_level_slots=port_holds,port_max_active_slots=port_active)


def representative(out, model, policy):
    return out/f"episode000_{model}_{policy}.npz"


def evaluate(key):
    episode,model,policy = key
    w = STATE
    spec = w["spec"]
    if model not in w["engines"]:
        w["engines"][model] = long_native.NativeRollout(native.MODEL,w["device"],model)
    bg = np.repeat(w["backgrounds"][episode],10,axis=0).astype(np.float64)
    q,delta = drive(w["engines"][model],bg,spec,w["weights"],policy,w["catalogue"])
    off,increment = bg[SLOT:].sum(1),delta.sum(1)
    rows,actions = [],[]
    for s,command in enumerate(q):
        actions.append(dict(episode=episode,model=model,policy=policy,slot=s,phase="control" if s<100 else "recovery",
                            blowing_kg=float(np.maximum(command,0).sum()*.1),suction_kg=float(np.maximum(-command,0).sum()*.1),
                            **{f"J{j:02d}":v for j,v in enumerate(command,1)}))
    for window,(lo,hi) in WINDOWS.items():
        cut = slice(lo*SLOT,hi*SLOT)
        metrics = flow_stats(q[lo:hi])
        rows.append(dict(episode=episode,model=model,policy=policy,window=window,
                         **native.score(off[cut],increment[cut]),mass_kg=metrics["blowing_kg"]+metrics["suction_kg"],
                         **metrics))
    if episode==0 and policy!="off":
        np.savez_compressed(representative(w["out"],model,policy),background=bg,commands=q,delta=delta)
    return key,rows,actions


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
    rollouts = [r for k in keys for r in results[k][0]]
    table(out/"rollouts.csv",rollouts)
    per_port = []
    for row in rollouts:
        if row["window"]=="full":
            for i,(held,on) in enumerate(zip(row["port_max_same_level_slots"],row["port_max_active_slots"]),1):
                per_port.append(dict(episode=row["episode"],model=row["model"],policy=row["policy"],
                                     port=f"J{i:02}",held_level_s=held/10,active_s=on/10))
    table(out/"port_holds.csv",per_port)
    table(out/"commands.csv",[r for k in keys for r in results[k][1]])
    return rollouts


def summarize(out, rows, config):
    groups = defaultdict(list)
    for row in rows:
        groups[row["model"],row["window"],row["policy"]].append(row)
    sums = [dict(model=m,window=w,policy=p,**native.win_counts([r["gain_N"] for r in batch]),
                 **{f"mean_{k}":float(np.mean([r[k] for r in batch])) for k in
                    ("off_rms_N","controlled_rms_N","gain_N","gain_pct","mass_kg","blowing_kg","suction_kg","active_slots","off_slots","off_fraction","single_slots","intermediate_slots","max_same_level_slots","long_holds")})
            for (m,w,p),batch in groups.items()]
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
    catalogue = load_catalogue(frozen,spec)
    checks = []
    for model,device in zip(MODELS,("cuda:0","cpu")):
        for policy in POLICIES[:-1]:
            path = Path(frozen["weights"][policy]["path"])
            with np.load(path,allow_pickle=False) as data:
                weights = {policy:dict(data)}
            engine = long_native.NativeRollout(native.MODEL,device,model)
            with np.load(representative(out,model,policy),allow_pickle=False) as saved:
                q,delta = drive(engine,saved["background"],spec,weights,policy,catalogue)
                np.testing.assert_array_equal(q,saved["commands"])
                checks.append(dict(model=model,policy=policy,device=device,decisions=100,steps=len(delta),
                                   **native.assert_agreement(saved["delta"],delta)))
    return checks


def figures(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(2,2,figsize=(13,6),sharex=True,layout="constrained")
    for k,model in enumerate(MODELS):
        for policy,color in zip(POLICIES,("#b04b2e","#086782","#777777")):
            with np.load(representative(out,model,policy),allow_pickle=False) as saved:
                background = saved["background"][SLOT:].sum(1)/1000
                time = (np.arange(len(background))+1)*DT
                axes[k,0].plot(time,background+saved["delta"].sum(1)/1000,lw=.6,color=color,label=policy)
                q = saved["commands"]
                if policy=="continuous":
                    for j in np.flatnonzero(q.any(0)):
                        axes[k,1].step(np.arange(len(q)+1)*.1,np.r_[q[:,j],0],where="post",lw=.8,label=f"J{j+1:02}")
        for ax in axes[k]:
            ax.set_xlim(0,10.3)
            ax.axvspan(10,10.3,color=".9",zorder=0)
            ax.grid(alpha=.2)
        axes[k,0].set_ylabel(f"{model}\nTotal force (kN)")
        axes[k,1].set_ylabel("Continuous policy flow (kg/s)")
        axes[k,1].legend(ncols=4,fontsize=7)
    for ax in axes[1]:
        ax.set_xlabel("Time since first decision (s)")
    axes[0,0].legend()
    fig.savefig(out/"representative.png",dpi=150)
    plt.close(fig)


def proxy_replay(response, q, catalogue):
    response.reset(1)
    frames = []
    for step, command in enumerate(q):
        active = np.flatnonzero(command)
        if len(active)==1:
            route = active[0]+1
            amplitude = command[active[0]]/1.43
        else:
            route = np.flatnonzero((catalogue==command).all(1)).item()
            amplitude = 0.
        frames.append(response.step(np.array([route],dtype=np.int32),np.array([amplitude],dtype=np.float32),step)[0])
    return np.concatenate(frames)


def hold_checks(out,frozen):
    spec = native.load_policies(frozen["base"])
    catalogue = load_catalogue(frozen,spec)
    profile_path = Path(frozen["profiles"]["path"])
    numerical,approx = [],[]
    q_hold = np.zeros((103,24))
    q_hold[:100,22] = -.913
    q_change = q_hold.copy()
    q_change[34:67,22] = -.487
    q_change[67:100,22] = .968
    for model,device in zip(MODELS,("cuda:0","cpu")):
        with np.load(profile_path,allow_pickle=False) as data:
            response = variable_flow_bank.Response(np,catalogue,data[f"on_{model}"],data[f"release_{model}"],
                                                   data["profile_map"],data["attenuation"])
        engine = long_native.NativeRollout(native.MODEL,device,model)
        with np.load(representative(out,model,"continuous"),allow_pickle=False) as saved:
            bg = saved["background"][SLOT:].reshape(-1,10,6).mean(1).sum(1)
            cases = [("100_slot_hold",q_hold),("amplitude_and_sign_change",q_change),("continuous_closed_loop",saved["commands"])]
        with np.load(representative(out,model,"discrete"),allow_pickle=False) as saved:
            cases.append(("discrete_closed_loop",saved["commands"]))
        for name,q in cases:
            whole = long_native.predict_full(native.MODEL,device,model,np.repeat(q,SLOT,axis=0))
            engine.reset()
            streamed = np.concatenate([engine.step(cmd) for cmd in q])
            numerical.append(dict(model=model,probe=name,native_steps=len(whole),
                                  **native.assert_agreement(streamed,whole)))
            native_1ms = streamed.reshape(-1,10,6).mean(1)
            quick = proxy_replay(response,q,catalogue)
            err = quick-native_1ms
            summed_error = err.sum(1)
            native_gain = native.score(bg,native_1ms.sum(1))["gain_N"]
            proxy_gain = native.score(bg,quick.sum(1,dtype=np.float64))["gain_N"]
            approx.append(dict(model=model,probe=name,bins=len(quick),
                               zone_rmse_N=np.sqrt((err**2).mean()),total_rmse_N=np.sqrt((summed_error**2).mean()),
                               total_max_N=np.max(abs(summed_error)),whole_native_gain_N=native_gain,
                               fast_gain_N=proxy_gain,fast_minus_native_gain_N=proxy_gain-native_gain))
    table(out/"hold_checks.csv",numerical)
    table(out/"proxy_approximation.csv",approx)


def report(out, summaries, paired, frozen, config):
    focused = [r for r in paired if r["left"]=="continuous" and r["right"]=="discrete"]
    n = config["background_count"]
    lines = ["# Task C 连续流量原生闭环", "",
             f"在 {n} 条新合成背景逐条配对。下表正值表示连续策略的合力去均值 RMS 更低。整窗包含 300 ms 全关恢复。",
             "", "| 模型 | 时窗 | 连续相对不限时离散（N） | 95% 配对区间（N） | 胜/负/平 |",
             "|---|---|---:|---:|---:|"]
    for r in focused:
        lines.append(f"| {r['model']} | {r['window']} | {r['mean_diff_N']:+.1f} | "
                     f"[{r['low_N']:+.1f}, {r['high_N']:+.1f}] | {r['wins']}/{r['losses']}/{r['ties']} |")
    lines.extend(["","喷气和吸气按各自绝对质量统计。档间频率以 100 个控制槽为分母，按实际浮点命令计算。",
                  "", "| 模型 | 策略 | 整窗 RMS 降幅（N） | 喷气（kg） | 吸气（kg） | 档间槽比例 | 全关比例 |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for m in MODELS:
        for p in POLICIES:
            w = {r["window"]:r for r in summaries if r["model"]==m and r["policy"]==p}
            r = w["full"]
            off = (w["first_half"]["mean_off_fraction"]+w["second_half"]["mean_off_fraction"])/2
            lines.append(f"| {m} | {p} | {r['mean_gain_N']:.1f} | {r['mean_blowing_kg']:.3f} | "
                         f"{r['mean_suction_kg']:.3f} | {r['mean_intermediate_slots']/100:.1%} | {off:.1%} |")
    lines.extend(["", "合成背景用 1 ms 桶值持有。闭环用真实 24 维有符号命令和 0.1 ms 原生时步。"
                  "长持续、非标定喷口及档间流量均涉及冻结代理外推。实际减振和流量可行性仍待配对 CFD 验证。新增 CFD 为零。",
                  "训练用 1 ms 插值响应，独立评分使用 0.1 ms 原生推进。快代理误差表固定命令，比较相同 1 ms 样本下的波形和评分差。",
                  "", "| 冻结策略 | 种子 | 训练代理选型宽注意力（N） | 训练代理选型局部（N） |",
                  "|---|---:|---:|---:|"])
    for policy in POLICIES[:2]:
        row = frozen["weights"][policy]
        sel = row["selection_mean_N"]
        lines.append(f"| {policy} | {row['seed']} | {sel['attention64']:.1f} | {sel['local']:.1f} |")
    lines.extend(["", "[逐窗汇总](summary.csv) · [逐背景配对](paired_episodes.csv) · [逐槽喷口时序](commands.csv) · "
                  "[各口保持长度](port_holds.csv) · [整段保持核查](hold_checks.csv) · [快代理固定命令误差](proxy_approximation.csv) · [代表图](representative.png) · "
                  "[复放收据](replay.json) · [完成收据](result.json)"])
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
        save(out/"replay.json",dict(checks=replay(out,frozen),same_commands=True))
        hold_checks(out,frozen)
        figures(out)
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

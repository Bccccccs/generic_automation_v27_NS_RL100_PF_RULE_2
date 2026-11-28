"""Audit the hold profiles, then train and freeze the two variable-flow policies."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

from flow_control.cli import taskc_long_feedback as prior, taskc_long_variable_flow as trial
from flow_control.cli.taskb_deep24 import checked
from flow_control.cli.taskb_spatial24 import FLAGS, ROOT, save, table
from flow_control.cli.taskc_deep24 import FIT_ROWS, read_reference
from flow_control.rom.taskb_ssnn_data import sha256
from flow_control.taskc import long_native, variable_flow_bank as bank, variable_flow_rl as rl


def load_parameters(path):
    with np.load(path,allow_pickle=False) as stored:
        shared = (stored["profile_map"],stored["attenuation"])
        return {m:(stored[f"on_{m}"],stored[f"release_{m}"],*shared) for m in prior.MODELS}


def _test_sequences(catalogue):
    def constant(route,flow):
        return [(route,flow)]*100
    fixed = 25
    port = int(np.flatnonzero(catalogue[fixed])[0])+1
    keep = catalogue[fixed,port-1]
    yield "nominal_10s_hold",constant(2,1.43)
    yield "negative_interior_10s_hold",constant(4,-.52)
    yield "positive_interior_10s_hold",constant(10,.997)
    yield "two_port_10s_hold",constant(fixed,0.)
    yield "level_changes_and_reversal",[(2,1.43)]*20+[(2,.715)]*11+[(2,.91)]*28+[(2,-.62)]*31+[(0,0.)]*10
    yield "one_port_retained_across_pair",[(fixed,0.)]*50+[(port,keep)]*50
    yield "dense_alternation",[(2,.891),(9,-.944),(fixed,0.),(3,.67),(0,0.)]*20


def _old_wave(commands, old_commands, kernels, initial):
    matches = (commands[:,None,:]==old_commands[None,:,:]).all(2)
    if not matches.any(1).all():
        return None
    wave = np.zeros((len(commands),rl.TICKS,6))
    ids = matches.argmax(1)
    for i,a in enumerate(ids):
        block = initial[a] if i==0 else kernels[ids[i-1],a]
        count = min(len(ids)-i,len(block))
        wave[i:i+count] += block[:count]
    return wave.reshape(-1,6)


def audit_profiles(out, previous, catalogue, contract):
    params = load_parameters(out/trial.PROFILE_FILE)
    old_catalogue = np.asarray(trial.read(previous/"slate.json")["commands"])
    old_path = Path(contract["inputs"]["response_bank.npz"]["path"])
    checks = []
    with np.load(old_path,allow_pickle=False) as prior_archive:
        for device,model in zip(prior.DEVICES,prior.MODELS):
            old_k = prior_archive[f"kernels_{model}"]
            old_initial = prior_archive[f"initial_{model}"]
            response = bank.Response(np,catalogue,*params[model])
            for name,sequence in _test_sequences(catalogue):
                sequence += [(0,0.)]*rl.TAIL
                commands = np.stack([rl.command(catalogue,i,q) for i,q in sequence])
                response.reset(1)
                predicted = np.concatenate([response.step(np.array([i]),np.array([q/bank.MAX_FLOW],np.float32),s)[0]
                                            for s,(i,q) in enumerate(sequence)])
                native = long_native.predict_full(Path(contract["model"]),f"cuda:{device}",model,
                                                  np.repeat(commands,long_native.SLOT,axis=0))
                native = native.reshape(len(predicted),long_native.SLOT//rl.TICKS,6).mean(1)
                err = (predicted-native).sum(1)
                rmse = float(np.sqrt(np.mean(err**2)))
                old = _old_wave(commands,old_catalogue,old_k,old_initial)
                old_rmse = None if old is None else float(np.sqrt(np.mean(((old-native).sum(1))**2)))
                tail = slice(8000,10000)
                steady_native,steady_fast = float(native[tail].sum(1).mean()),float(predicted[tail].sum(1).mean())
                if not np.isfinite(predicted).all() or (name.endswith("10s_hold") and abs(steady_fast-steady_native)>20):
                    raise ValueError(f"{model} {name} 长保持代理核验失败，稳态差 {steady_fast-steady_native:.3f} N")
                checks.append(dict(model=model,probe=name,total_rmse_N=rmse,old_kernel_total_rmse_N=old_rmse,
                                   max_total_error_N=float(abs(err).max()),steady_8to10s_native_N=steady_native,
                                   steady_8to10s_proxy_N=steady_fast,absolute_mass_kg=float(abs(commands).sum()*.1),
                                   maximum_same_level_slots=100 if name.endswith("10s_hold") else None))
    table(out/"proxy_native_audit.csv",checks)
    prior.log(out,"Native replay audit passed for both models, including 10 s holds and fractional flow changes")


def audit_rollout(result,catalogue,mode):
    routes, levels = result["routes"],result["levels"]
    if (routes.shape!=levels.shape or routes.shape[1]!=prior.SLOTS or routes.min()<0 or routes.max()>=len(catalogue)
            or any(not np.isfinite(v).all() for v in result.values()) or (abs(levels)>1).any()):
        raise ValueError("评分回放的路线、幅值或合力无效")
    single = (routes>0)&(routes<=24)
    if (levels[~single]!=0).any() or (mode=="discrete" and not np.isin(levels[single],rl.LEVELS[:4]).all()):
        raise ValueError("评分回放的单口档位或固定双口幅值无效")
    np.testing.assert_allclose(result["off_N"]-result["on_N"],result["gain_N"],rtol=0,atol=1e-7)
    q = catalogue[routes].copy()
    i,j = np.nonzero(single)
    q[i,j,routes[single]-1] = levels[single].astype(float)*bank.MAX_FLOW
    blow, suction = np.maximum(q,0).sum((1,2))*.1, np.maximum(-q,0).sum((1,2))*.1
    np.testing.assert_allclose(blow,result["blowing_kg"],rtol=0,atol=1e-6)
    np.testing.assert_allclose(suction,result["suction_kg"],rtol=0,atol=1e-6)
    return dict(mean_blowing_kg=float(blow.mean()),mean_suction_kg=float(suction.mean()),
                above_old_budget=int((blow+suction>5.72+1e-9).sum()),
                intermediate_slots=int((single & ~np.isin(levels,rl.LEVELS)).sum()),
                single_slots=int((single&(levels!=0)).sum()))


def train_mode(out,previous,mode,device,center,scale):
    experiment = trial.read(out/"experiment.json")
    trained_model = experiment["trained_model"]
    selection_model = experiment.get("selection_model")
    chart = trial.read(out/"catalogue.json")
    q, groups = np.asarray(chart["commands"]), chart["groups"]
    train = np.load(previous/"background_train.npy",mmap_mode="r")
    select = np.load(previous/"background_selection.npy",mmap_mode="r")
    profiles = load_parameters(out/trial.PROFILE_FILE)
    entries, rows = [],[]
    for seed in prior.SEEDS:
        def progress(row):
            prior.publish(out/f"state_{mode}.json",dict(mode=mode,device=device,seed=seed,**row))
            prior.log(out,f"{mode} GPU{device} seed={seed} update={row['update']}/{prior.UPDATES} gain_N={row['gain_N']:.3f}")
        weights,history = rl.fit(seed,mode,train,q,groups,profiles[trained_model],center,scale,device=device,
                                 updates=prior.UPDATES,batch_size=prior.BATCH,progress=progress)
        if history[-1]["decisions"]!=prior.UPDATES*prior.BATCH*prior.SLOTS or not all(
                np.isfinite(x).all() for x in weights.values()):
            raise ValueError("权重无效或未完成训练")
        path = out/f"{mode}_s{seed}.npz"
        np.savez(path,**weights)
        scores,stats = {},{}
        for model in prior.MODELS:
            result = rl.rollout(weights,select,q,profiles[model],device)
            stats[model] = audit_rollout(result,q,mode)
            scores[model] = float(result["gain_N"].mean())
        selection_score = min(scores.values()) if selection_model is None else scores[selection_model]
        entry = dict(mode=mode,seed=seed,device=device,file=path.name,sha256=sha256(path),
                     selection_mean_N=scores,selection_N=selection_score,selection_actions=stats)
        save(out/f"selection_{mode}_s{seed}.json",entry)
        curve = [dict(mode=mode,seed=seed,device=device,**row) for row in history]
        table(out/f"training_{mode}_s{seed}.csv",curve)
        entries.append(entry)
        rows.extend(curve)
        prior.log(out,f"{mode} seed={seed} selection {scores}, actions {stats}")
    return entries,rows


def run_training(out,previous):
    experiment = trial.read(out/"experiment.json")
    build = trial.read(out/"profile_build.json")
    if Path(experiment["source_trial"]) != previous or (out/"training_contract.json").exists():
        raise ValueError("训练来源目录不符或已启动过训练，请使用新产物目录")
    checked(out/trial.PROFILE_FILE,build["archive_sha256"])
    checked(out/"catalogue.json",build["catalogue_sha256"])
    for file in ("background_train.npy","background_selection.npy","response_bank.npz","slate.json"):
        checked(previous/file,experiment["inputs"][file]["sha256"])
    paths = [Path(__file__),Path(rl.__file__),Path(bank.__file__),Path(long_native.__file__),Path(trial.__file__),
             ROOT/"flow_control/taskc/long_rl.py",ROOT/"scripts/workflow.py"]
    save(out/"training_contract.json",dict(started_utc=prior.stamp(), training_seed=prior.SEEDS,
         profiles_sha256=build["archive_sha256"], catalogue_sha256=build["catalogue_sha256"],
         experiment_sha256=sha256(out/"experiment.json"), exploration=rl.long_rl.EXPLORATION,
         normal_latent_sigma=rl.SIGMA, discrete_amplitude_levels_kg_s=[-1.43,-.715,.715,1.43],
         objective=experiment["objective"], weight_contract="decision + command in variable_flow_rl",
         source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in paths}))
    prior.state(out,"AUDITING_HOLD_PROFILES")
    chart = trial.read(out/"catalogue.json")
    audit_profiles(out,previous,np.asarray(chart["commands"]),experiment)
    ref = Path(experiment["model"])/"off_reference.csv"
    trace = read_reference(ref,FIT_ROWS)
    center,scale = trace.mean(0),np.maximum(trace.std(0),1.)
    prior.state(out,"TRAINING",progress_files=[f"state_{m}.json" for m in trial.MODES])
    started = time.monotonic()
    with ProcessPoolExecutor(2,mp_context=mp.get_context("spawn")) as pool:
        jobs = [pool.submit(train_mode,out,previous,m,d,center,scale) for m,d in zip(trial.MODES,prior.DEVICES)]
        results = [task.result() for task in jobs]
    entries = [entry for es,_ in results for entry in es]
    rows = [row for _,history in results for row in history]
    for seed in prior.SEEDS:
        traces = [tuple(r["background_sha256"] for r in rows if r["mode"]==mode and r["seed"]==seed)
                  for mode in trial.MODES]
        if traces[0]!=traces[1]:
            raise ValueError("配对训练背景抽样不一致")
    selected = {m:max((e for e in entries if e["mode"]==m),key=lambda e:e["selection_N"]) for m in trial.MODES}
    table(out/"training.csv",rows)
    table(out/"selection.csv",[dict(mode=e["mode"],seed=e["seed"],model=m,gain_N=e["selection_mean_N"][m],
                                    selection_N=e["selection_N"],selected=e is selected[e["mode"]],
                                    **e["selection_actions"][m])
                               for e in entries for m in prior.MODELS])
    lock = dict(schema_version=1, created_utc=prior.stamp(), selected=selected,candidates=entries, slots=prior.SLOTS,
                gamma=1.,gae_lambda=1., model=experiment["model"],model_lock_sha256=experiment["model_lock_sha256"],
                catalogue_file="catalogue.json",catalogue_sha256=build["catalogue_sha256"],
                experiment_file="experiment.json",experiment_sha256=sha256(out/"experiment.json"),
                training_contract_sha256=sha256(out/"training_contract.json"),training_sha256=sha256(out/"training.csv"),
                selection_sha256=sha256(out/"selection.csv"),proxy_audit_sha256=sha256(out/"proxy_native_audit.csv"),
                command_module="flow_control.taskc.variable_flow_rl", old_policy=experiment["old_policy"],
                cfd_steps=0,sealed_read=False,**FLAGS)
    prior.publish(out/trial.LOCK,lock)
    prior.state(out,"POLICIES_FROZEN",seeds={m:e["seed"] for m,e in selected.items()},
                elapsed_training_s=round(time.monotonic()-started,1))

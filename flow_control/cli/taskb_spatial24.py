"""Train a measured-geometry 24-input spatial ROM and replay arbitrary signed action schedules."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from flow_control import taskb_ssnn_data as dataset
from flow_control.rom import taskb_spatial24 as spatial
from flow_control.rom import taskb_ssnn_data as data
from flow_control.rom.taskb_spatial_geometry import read_geometry

INPUTS = tuple(f"cmd_massflow_{j:02}" for j in range(1,25))
METHODS = ("network","additive","fixed_geometry","known_only","zero")
ROOT = Path(__file__).resolve().parents[2]
FLAGS = dict(rl_ready=False, cfd_replacement_accepted=False)


def save(path, value):
    with path.open("x") as stream:
        json.dump(value,stream,indent=2,ensure_ascii=False,allow_nan=False)
        stream.write("\n")


def table(path, rows):
    with path.open("x",newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_training(directory):
    rows = {r["case_id"]:r for r in dataset.validate_split_manifest(directory) if r["split"] == "train"}
    contract = json.loads((directory/"data_contract.json").read_text())
    if (contract["input_columns"] != [f"J{j:02}" for j in data.JETS] or tuple(contract["output_columns"]) != data.FORCES
            or contract["initial_time_s"] != data.START or contract["native_dt_s"] != data.SOLVER_DT):
        raise ValueError("训练数据的输入、输出或时间合同不符")
    times, ref = dataset.load_reference(directory, dt_s=data.SOLVER_DT)
    np.testing.assert_allclose(times, data.model_times(len(ref),data.SOLVER_DT), atol=1e-8, rtol=0)
    cases = []
    for arr in dataset.load_cases(directory,"train",dt_s=data.SOLVER_DT,allow_provisional=True):
        row = rows[arr["case_id"]]
        n = int(row["planned_steps"])
        np.testing.assert_allclose(arr["t_end_s"],times[:n],atol=1e-8,rtol=0)
        np.testing.assert_allclose(arr["t_start_s"],times[:n]-data.SOLVER_DT,atol=1e-8,rtol=0)
        np.testing.assert_array_equal(arr["reference_fz_n"],ref[:n])
        np.testing.assert_array_equal(arr["delta_fz_n"],arr["fz_n"]-ref[:n])
        mask = arr["loss_mask"]
        if (mask.dtype != np.bool_ or not np.array_equal(mask,np.arange(n)>=int(row["prefix_masked_steps"]))
                or any(arr[k].shape != (n,6) or not np.isfinite(arr[k]).all()
                       for k in ("u_cmd_kg_s","u_actual_kg_s","delta_fz_n"))):
            raise ValueError(f"训练时序或损失掩码无效 {row['case_id']}")
        cases.append(data.Case(row["case_id"], "train", row["kind"], arr["u_cmd_kg_s"],
                               arr["u_actual_kg_s"], arr["delta_fz_n"], mask, row["family_id"]))
    if len(cases) != len(rows) or not len(cases):
        raise ValueError("训练数据清单缺少已放行的轨迹")
    return cases,ref,contract


def metrics(pred, target, reference):
    observed = reference + target
    estimated = reference + pred
    diff = pred-target
    zone = np.sqrt(np.mean(diff**2, axis=0))
    off = reference.sum(axis=1)
    true_sum = observed.sum(axis=1)
    pred_sum = estimated.sum(axis=1)
    return dict(wave_rmse_N=float(zone.mean()), sum_wave_rmse_N=float(np.sqrt(np.mean(diff.sum(1)**2))),
                true_mean_change_N=float((true_sum-off).mean()), pred_mean_change_N=float((pred_sum-off).mean()),
                mean_change_mae_N=float(abs(true_sum.mean()-pred_sum.mean())),
                true_rms_change_N=float(true_sum.std()-off.std()), pred_rms_change_N=float(pred_sum.std()-off.std()),
                rms_change_mae_N=float(abs(pred_sum.std()-true_sum.std())), **dict(zip(data.FORCES,zone.tolist())))


def lock_folds(out, cases, features, zones):
    folds = {}
    for held in data.JETS:
        donors = [j for j in data.JETS if j!=held]
        fit = [c for c in cases if held not in spatial.participants(c)]
        test = [c for c in cases if held in spatial.participants(c)]
        model, losses = spatial.train(fit,features,zones,donors)
        folder = out/f"leave_J{held:02}"
        folder.mkdir()
        hashes = {}
        for c in test:
            commands = spatial.pack_commands(c.commands)
            prediction, additive = model.predict(commands)
            fixed = model.additive(commands, fixed=True)
            commands[:,held-1] = 0.
            known = model.predict(commands)[0]
            path = folder/(c.case_id+".npz")
            np.savez_compressed(path,network=prediction,additive=additive,fixed_geometry=fixed,known_only=known)
            hashes[c.case_id] = data.sha256(path)
        folds[held] = dict(fit=[c.case_id for c in fit], donors=donors, losses=losses, curves=hashes)
        print(f"J{held:02} 预测完成，拟合 {len(fit)}，留出 {len(test)}",flush=True)
    save(out/"fold_lock.json",dict(folds=folds,created_utc=datetime.now(timezone.utc).isoformat()))


def score_folds(out, cases, ref):
    fold_lock = json.loads((out/"fold_lock.json").read_text())
    by_id = {c.case_id:c for c in cases}
    rows = []
    for held, fold in fold_lock["folds"].items():
        for cid, digest in fold["curves"].items():
            case = by_id[cid]
            path = out/f"leave_J{int(held):02}"/(cid+".npz")
            if data.sha256(path)!=digest or cid in fold["fit"] or int(held) not in spatial.participants(case):
                raise ValueError("留口清单或预测内容改变")
            windows = dict(full=slice(None),mask=case.mask,tail100ms=slice(-1000,None))
            with np.load(path, allow_pickle=False) as curves:
                for method in METHODS:
                    pred = np.zeros_like(case.delta) if method=="zero" else curves[method]
                    for window, ix in windows.items():
                        if not len(pred[ix]):
                            continue
                        values = metrics(pred[ix],case.delta[ix],ref[:len(pred)][ix])
                        rows.append(dict(held=int(held),case=cid,kind=case.kind,method=method,window=window,**values))
    table(out/"fold_case_scores.csv",rows)
    summary = []
    for kind,method,window in sorted(set((r["kind"],r["method"],r["window"]) for r in rows)):
        group = [r for r in rows if (r["kind"],r["method"],r["window"])==(kind,method,window)]
        ports = sorted({r["held"] for r in group})
        means = {}
        for k in ("wave_rmse_N","sum_wave_rmse_N","mean_change_mae_N","rms_change_mae_N"):
            means[k] = float(np.mean([np.mean([r[k] for r in group if r["held"]==j]) for j in ports]))
        summary.append(dict(kind=kind,method=method,window=window,folds=len(ports),
                            unique_cases=len({r["case"] for r in group}),**means))
    table(out/"fold_summary.csv",summary)


def train_run(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    features,g = read_geometry(args.inspection,args.mapping)
    cases,ref,contract = load_training(args.data)
    zones = g["region_index"]
    files = ("flow_control/rom/taskb_spatial24.py", "flow_control/rom/taskb_spatial_geometry.py",
             "flow_control/rom/taskb_signed_kernel.py", "flow_control/cli/taskb_spatial24.py")
    source = out/"frozen_source"
    source.mkdir()
    for name in files:
        dst = source/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,dst)
    spec = dict(
        seed=spatial.SEED, epochs_per_head=spatial.EPOCHS, stride_for_loss=spatial.TRAIN_STRIDE,
        dt_s=data.SOLVER_DT, cpu_threads=torch.get_num_threads(), geometry=g,
        input_order=[f"J{j:02}" for j in range(1,25)], output_order=data.FORCES,
        source_sha256={name:data.sha256(source/name) for name in files},
        train_ids=[c.case_id for c in cases], mask_steps=sum(int(c.mask.sum()) for c in cases),
        manifest_sha256=data.sha256(args.data/"dataset_manifest.csv"), data_contract_sha256=data.sha256(args.data/"data_contract.json"),
        snapshot_sha256=contract["initial_snapshot_sha256"], root_template_sha256=contract["root_template_sha256"],
        scoring="Fixed training budget. Outer folds exclude every case containing the held mouth. Equal port weight.",
        **FLAGS)
    save(out/"study_plan.json",spec)
    model, history = spatial.train(cases,features,zones,list(data.JETS))
    packet = out/"model.pt"
    model.save(packet)
    loaded = spatial.SpatialROM.load(packet)
    probe = np.zeros((1100,24))
    for idx in range(24):
        probe[10+idx:300+idx,idx] = -1.43 if idx%2 else 1.43
    before = model.predict(probe)[0]
    after = loaded.predict(probe)[0]
    np.testing.assert_array_equal(before,after)
    for cut in (5,155,310,700):
        np.testing.assert_allclose(after[:cut], loaded.predict(probe[:cut])[0],rtol=0,atol=1e-8)
    if not np.isfinite(after).all() or np.any(loaded.predict(np.zeros((100,24)))[0]):
        raise ValueError("预测非有限或全关基线非零")
    routes = []
    for j in range(1,25):
        keys,w = model.routes(j)
        for (donor,flip),coef in zip(keys,w):
            routes.append(dict(jet=j,donor=donor,mirror=flip,weight=float(coef)))
    table(out/"donor_weights.csv",routes)
    save(out/"fit_history.json",history)
    shutil.copyfile(args.data/"reference_fz.csv",out/"off_reference.csv")
    save(out/"model_lock.json",dict(created_utc=datetime.now(timezone.utc).isoformat(),
         model_sha256=data.sha256(packet),off_sha256=data.sha256(out/"off_reference.csv"),
         config_sha256=data.sha256(out/"study_plan.json"), network_parameters=sum(p.numel() for p in model.network.parameters()),
         training_cases=len(cases), verified_replay=True, **FLAGS))
    if args.leave_one_out:
        lock_folds(out,cases,features,zones)
        score_folds(out,cases,ref)


def refine_run(args):
    from flow_control.rom import taskb_spatial_refine as local

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    geometry, measured = read_geometry(args.inspection, args.mapping)
    cases, ref, contract = load_training(args.data)
    sources = ("flow_control/rom/taskb_spatial_refine.py", "flow_control/rom/taskb_spatial24.py",
               "flow_control/rom/taskb_spatial_geometry.py", "flow_control/rom/taskb_signed_kernel.py",
               "flow_control/rom/taskb_ssnn_memory.py", "flow_control/cli/taskb_spatial24.py")
    digests = {}
    for name in sources:
        copy = out / "frozen_source" / name
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, copy)
        digests[name] = data.sha256(copy)
    save(out / "study_plan.json", dict(architecture=local.FORMAT, seed=args.seed, geometry=measured,
         input_order=[f"J{j:02}" for j in range(1, 25)], output_order=data.FORCES, dt_s=data.SOLVER_DT,
         train_ids=[c.case_id for c in cases], loss_stride=local.STRIDE, gain_epochs=local.GAIN_EPOCHS,
         memory_epochs=local.MEMORY_EPOCHS, fit_steps_before_stride=sum(int(c.mask.sum()) for c in cases),
         snapshot_sha256=contract["initial_snapshot_sha256"], template_sha256=contract["root_template_sha256"],
         split_manifest_sha256=data.sha256(args.data / "split_manifest.csv"),
         dataset_sha256=data.sha256(args.data / "dataset_manifest.csv"), source_sha256=digests, **FLAGS))
    model, history = local.train(cases, ref, geometry, measured["region_index"], list(data.JETS), args.seed)
    model.save(out / "model.pt")
    save(out / "fit_history.json", history)
    shutil.copyfile(args.data / "reference_fz.csv", out / "off_reference.csv")
    reloaded = local.LocalMemoryROM.load(out / "model.pt")
    probe = np.zeros((800, 24))
    for i in range(24):
        probe[5 + i:60 + i, i] = .95 if i % 2 else -1.43
    probe[330:390, 3] = 1.43
    full, _ = model.predict(probe)
    np.testing.assert_array_equal(full, reloaded.predict(probe)[0])
    for cut in (3, 32, 113, 355):
        np.testing.assert_allclose(full[:cut], reloaded.predict(probe[:cut])[0], rtol=2e-6, atol=1e-3)
    np.testing.assert_array_equal(reloaded.predict(np.zeros((50, 24)))[0], np.zeros((50, 6)))
    count = sum(p.numel() for head in (model.gain, model.memory) for p in head.parameters())
    save(out / "model_lock.json", dict(architecture=local.FORMAT, created_utc=datetime.now(timezone.utc).isoformat(),
         model_sha256=data.sha256(out / "model.pt"), off_sha256=data.sha256(out / "off_reference.csv"),
         study_sha256=data.sha256(out / "study_plan.json"), network_parameters=count,
         training_cases=len(cases), verified_replay=True, **FLAGS))


def load_model(path):
    lock = json.loads((path/"model_lock.json").read_text())
    if data.sha256(path/"model.pt") != lock["model_sha256"]:
        raise ValueError("模型指纹不符")
    if "architecture" in lock:
        from flow_control.rom.taskb_spatial_refine import FORMAT, LocalMemoryROM
        if lock["architecture"] != FORMAT:
            raise ValueError("未知的 24 口模型结构")
        return LocalMemoryROM.load(path/"model.pt")
    return spatial.SpatialROM.load(path/"model.pt")


def schedule(path):
    values = data.read_csv(path,("t_start","t_end",*INPUTS))
    edges = values[0,0] + data.SOLVER_DT*np.arange(len(values)+1)
    np.testing.assert_allclose(values[:,:2],np.column_stack((edges[:-1],edges[1:])),rtol=0,atol=1e-8)
    return values[:,1], values[:,2:]


def predict_run(args):
    model = load_model(args.model)
    t,u = schedule(args.schedule)
    pred,_ = model.predict(u)
    columns = ["physical_time", *["delta_"+c for c in data.FORCES]]
    values = [t[:,None], pred]
    if not args.delta_only:
        if abs(t[0]-data.START-data.SOLVER_DT)>1e-8:
            raise ValueError("跨相位只支持 --delta-only 的探索性响应迁移。绝对力需同相位全关参考")
        f = args.model/"off_reference.csv"
        if data.sha256(f) != json.loads((args.model/"model_lock.json").read_text())["off_sha256"]:
            raise ValueError("全关参考指纹不符")
        base = data.read_csv(f,("physical_time",*data.FORCES))[:len(t)]
        np.testing.assert_allclose(base[:,0],t,rtol=0,atol=1e-8)
        values.append(base[:,1:]+pred)
        columns.extend(data.FORCES)
    with args.out.open("x") as stream:
        np.savetxt(stream,np.column_stack(values),delimiter=",",header=",".join(columns),comments="",fmt="%.17g")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage",required=True)
    training = sub.add_parser("train")
    refinement = sub.add_parser("refine", help="在训练工况上拟合同车段空间迁移与阻尼记忆网络")
    for command in (training, refinement):
        for name in ("data", "inspection", "out"):
            command.add_argument("--" + name, type=Path, required=True)
        command.add_argument("--mapping", type=Path, default=ROOT/"configs/mappings/B02_report_mapping.csv")
    refinement.add_argument("--seed", type=int, default=29)
    training.add_argument("--leave-one-out",action="store_true")
    prediction = sub.add_parser("predict")
    for name in ("model","schedule","out"):
        prediction.add_argument("--"+name,type=Path,required=True)
    prediction.add_argument("--delta-only",action="store_true")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    if args.stage == "refine":
        refine_run(args)
        return 0
    (train_run if args.stage=="train" else predict_run)(args)
    return 0

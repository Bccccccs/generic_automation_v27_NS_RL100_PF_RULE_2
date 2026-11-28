"""Fit geometry-aware deep residual ROMs and forecast native six-zone force histories."""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from flow_control.cli import taskb_spatial24 as common
from flow_control.rom import taskb_deep24 as deep, taskb_spatial24 as spatial
from flow_control.rom import taskb_spatial_refine as local, taskb_ssnn_data as data
from flow_control.rom.taskb_spatial_geometry import read_geometry


def checked(path, expected):
    if data.sha256(path) != expected:
        raise ValueError(f"文件指纹已改变 {path}")
    return path


def split(cases, held):
    jets = set(held)
    if len(jets) != len(held) or len(jets) > 2 or not jets.issubset(data.JETS):
        raise ValueError("留出须为一或两个不同的训练喷口")
    test = [c for c in cases if jets and jets.issubset(spatial.participants(c))]
    if jets and not test:
        raise ValueError("此喷口组合没有受控工况")
    held_ids = {c.case_id for c in test}
    fit = [c for c in cases if c.case_id not in held_ids]
    donors = sorted(set(data.JETS)-jets if len(jets) == 1 else set(data.JETS))
    return fit, test, donors


def fit_run(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cases, ref, contract = common.load_training(args.data)
    geometry, measured = read_geometry(args.inspection, args.mapping)
    fit, test, donors = split(cases, args.hold)
    sources = ("flow_control/rom/taskb_deep24.py", "flow_control/cli/taskb_deep24.py",
               "flow_control/rom/taskb_spatial_refine.py", "flow_control/rom/taskb_spatial24.py",
               "flow_control/rom/taskb_ssnn_memory.py","flow_control/rom/taskb_signed_kernel.py",
               "flow_control/rom/taskb_spatial_geometry.py","flow_control/cli/taskb_spatial24.py")
    source_sha = {name: data.sha256(common.ROOT/name) for name in sources}
    common.save(out/"fit_contract.json", dict(geometry=measured, fit=[c.case_id for c in fit],
                holdout=[c.case_id for c in test], donors=donors, hold=args.hold, fit_phase_s=data.START,
                snapshot_sha256=contract["initial_snapshot_sha256"], template_sha256=contract["root_template_sha256"],
                data_sha256=data.sha256(args.data/"dataset_manifest.csv"), split_sha256=data.sha256(args.data/"split_manifest.csv"),
                seeds=[29,17] if args.check_seed else [29], variants=args.variants,
                updates_by_variant={v: deep.GRID_UPDATES if v in deep.GRID_VARIANTS else deep.UPDATES for v in args.variants},
                updates=(deep.GRID_UPDATES if all(v in deep.GRID_VARIANTS for v in args.variants) else deep.UPDATES),
                sources=source_sha, dt_s=data.SOLVER_DT, **common.FLAGS))
    anchor, records = deep.prepare(fit, ref, geometry, measured["region_index"], donors)
    anchor.save(out/"anchor.pt")
    anchor_hash = data.sha256(out/"anchor.pt")
    diagnostics = []
    for record in records:
        _, _, _, base, truth, off = record.fields
        diagnostic = common.metrics(base*deep.FORCE_SCALE, truth*deep.FORCE_SCALE, off*deep.FORCE_SCALE)
        diagnostics.append(dict(case=record.case_id, kind=record.kind, method="base", **diagnostic))
    plans = [(v, 29) for v in args.variants]
    if args.check_seed:
        plans.append(("attention64", 17))
    heads, weights, history = {}, {}, {}
    for variant, seed in plans:
        name = variant if seed == 29 else f"{variant}_s{seed}"
        head, history[name] = deep.train_head(records, variant, seed)
        deep.save_head(out/(name+".pt"), head, variant, anchor_hash)
        heads[name] = head
        weights[name] = dict(file_sha256=data.sha256(out/(name+".pt")), seed=seed, variant=variant,
                             residual_parameters=sum(p.numel() for p in head.parameters()))
        for record in records:
            zone, force, gate, base, truth, off = record.fields
            pred = deep.evaluate_head(head, zone, force, gate, base.astype(float)*deep.FORCE_SCALE)
            diagnostic = common.metrics(pred, truth*deep.FORCE_SCALE, off*deep.FORCE_SCALE)
            diagnostics.append(dict(case=record.case_id, kind=record.kind, method=name, **diagnostic))
        print(out.name, name, "finished", flush=True)
    common.table(out/"fit_scores.csv", diagnostics)
    common.save(out/"fit_history.json", history)
    shutil.copyfile(args.data/"reference_fz.csv", out/"off_reference.csv")
    common.save(out/"model_lock.json", dict(architecture=deep.FORMAT, created_utc=datetime.now(timezone.utc).isoformat(),
                anchor_sha256=anchor_hash, anchor_parameters=sum(p.numel() for h in (anchor.gain,anchor.memory) for p in h.parameters()),
                heads=weights, off_sha256=data.sha256(out/"off_reference.csv"),
                fit_contract_sha256=data.sha256(out/"fit_contract.json"), **common.FLAGS))
    if test:
        folder = out/"forecasts"
        folder.mkdir()
        hashes = {}
        for c in test:
            u = spatial.pack_commands(c.commands)
            curves = deep.predict_heads(anchor, heads, u)
            curves["base"] = anchor.predict(u)[0]
            path = folder/(c.case_id+".npz")
            np.savez_compressed(path, **curves)
            hashes[c.case_id] = data.sha256(path)
        common.save(out/"forecast_lock.json", dict(created_utc=datetime.now(timezone.utc).isoformat(),
                    model=data.sha256(out/"model_lock.json"), curves=hashes))


def load_bundle(path, names):
    lock = json.loads((path/"model_lock.json").read_text())
    if lock["architecture"] != deep.FORMAT:
        raise ValueError("深层模型格式不符")
    checked(path/"fit_contract.json", lock["fit_contract_sha256"])
    anchor = local.LocalMemoryROM.load(checked(path/"anchor.pt", lock["anchor_sha256"]))
    heads = {}
    for name in names:
        if name not in lock["heads"]:
            raise ValueError(f"模型包没有分支 {name}")
        file = checked(path/(name+".pt"), lock["heads"][name]["file_sha256"])
        heads[name] = deep.load_head(file, anchor, lock["anchor_sha256"]).head
    return anchor, heads, lock


def predict_run(args):
    anchor, heads, lock = load_bundle(args.model, [args.head])
    t, u = common.schedule(args.schedule)
    pred = deep.predict_heads(anchor, heads, u)[args.head]
    values = [t[:, None], pred]
    columns = ["physical_time", *["delta_"+c for c in data.FORCES]]
    if not args.delta_only:
        reference = checked(args.model/"off_reference.csv", lock["off_sha256"])
        off = data.read_csv(reference, ("physical_time", *data.FORCES))[:len(t)]
        if off.shape[0] != len(t) or not np.allclose(t, off[:, 0], atol=1e-8, rtol=0):
            raise ValueError("绝对升力需要同一初态和覆盖全窗的全关参考")
        values.append(pred+off[:, 1:])
        columns.extend(data.FORCES)
    with args.out.open("x") as stream:
        np.savetxt(stream, np.column_stack(values), delimiter=",", header=",".join(columns), comments="", fmt="%.17g")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    fit = sub.add_parser("train")
    forecast = sub.add_parser("predict")
    for name in ("data", "inspection", "out"):
        fit.add_argument("--"+name, type=Path, required=True)
    fit.add_argument("--mapping", type=Path, default=common.ROOT/"configs/mappings/B02_report_mapping.csv")
    fit.add_argument("--variants", nargs="+", choices=(*deep.LEGACY_VARIANTS, *deep.GRID_VARIANTS), default=list(deep.LEGACY_VARIANTS))
    fit.add_argument("--hold", type=int, nargs="*", default=[])
    fit.add_argument("--check-seed", action="store_true", help="用种子 17 重复宽注意力训练")
    for name in ("model", "schedule", "out"):
        forecast.add_argument("--"+name, type=Path, required=True)
    forecast.add_argument("--head", choices=(*deep.LEGACY_VARIANTS, *deep.GRID_VARIANTS, "attention64_s17"), default="attention64")
    forecast.add_argument("--delta-only", action="store_true")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    (fit_run if args.stage == "train" else predict_run)(args)
    return 0

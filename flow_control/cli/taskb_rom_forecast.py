"""Lock command-only forecasts of the historical single-snapshot response models."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from flow_control.cli import taskb_rom_compare as study, taskb_ssnn as cli, taskb_v3 as v3
from flow_control.rom import taskb_ssnn_data as data
from flow_control.rom.taskb_signed_kernel import interaction_features, predict_library


def load_library(path):
    library = {}
    with np.load(path, allow_pickle=False) as saved:
        for name in saved.files:
            jet, sign, q, kind, *width = name.split("_")
            group = (data.JETS.index(int(jet[1:])), 1 if sign == "p" else -1)
            values = library.setdefault(group, {}).setdefault(float(q), [None, {}])
            if kind == "on":
                values[0] = saved[name]
            else:
                values[1][int(width[0])] = saved[name]
    return library


def direction(value):
    if abs(value) <= 1e-6:
        return "无方向（数值零）"
    return "增加" if value > 0 else "降低"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--case", nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    started = datetime.now(timezone.utc).isoformat()
    out = cli.reserve_output(args.output_dir, parser)
    torch.set_num_threads(1)
    study.require(len(args.case) == len(set(args.case)) and all(Path(k).name == k for k in args.case), "工况名称错误")
    source = args.model_dir.resolve()
    lockfile = source/"prediction_lock.json"
    fitlock = v3.read_json(lockfile)
    study.verify(study.MODEL/"freeze_manifest.json", study.ANCHOR)
    parent = v3.read_json(study.MODEL/"freeze_manifest.json")
    study.require(fitlock["frozen_v3_sha256"] == study.ANCHOR, "冻结模型血缘不符")
    for f, sha in fitlock["weights"].items():
        study.verify(source/f, sha)
    study.verify(source/"preprocessing.json", parent["files"]["preprocessing.json"])
    for name in ("off_reference.csv", parent["backbone_weights"]):
        study.verify(study.MODEL/name, parent["files"][name])
    mapping = v3.read_json(source/"preprocessing.json")
    reference = data.read_reference(study.MODEL/"off_reference.csv", data.SOLVER_DT)
    library = load_library(source/"single_library.npz")
    fir = np.load(source/"signed_fir.npy", allow_pickle=False)
    interaction = np.load(source/"interaction.npy", allow_pickle=False)
    shrink = v3.read_json(source/"interaction_selection.json")["selected"]
    selected = v3.read_json(source/"historical_selection.json")["winner"]
    study.require(selected == "existing_signed_fir", "主候选在10个历史开发上的选择发生变化")
    backbone = v3.load_backbone(study.MODEL/parent["backbone_weights"])
    records, cases = [], {}
    for key in args.case:
        folder = args.inputs/key
        receipt = v3.read_json(folder/"input_receipt.json")
        schedule = folder/"input/actuation_schedule.csv"
        study.verify(schedule, receipt["schedule_sha256"])
        u = data.read_commands(schedule, data.SOLVER_DT)
        n = len(u)
        off = reference[:n]
        active = np.flatnonzero(np.any(u != 0, axis=1))
        study.require(len(active) and (n-active[-1]-1) == 3000, f"恢复段偏离300ms {key}")
        targeted = predict_library(library, u)
        forecasts = {"existing_signed_fir": cli.predict("pulse", fir, mapping, u),
                     "event_library": targeted, "interaction_cv": targeted + shrink * (interaction_features(u) @ interaction),
                     "frozen_v3": cli.predict("ssnn", backbone, mapping, u)}
        prediction = out/key
        prediction.mkdir()
        files = {}
        for model, delta in forecasts.items():
            study.require(np.isfinite(delta).all(), f"非有限预测 {key} {model}")
            path = prediction/(model+".csv")
            data.write_csv(path, ("physical_time", *data.DELTAS), np.column_stack((data.model_times(n, data.SOLVER_DT), delta)))
            files[model] = data.sha256(path)
            for window, steps in (("full", n), ("recovery", 3000), ("tail", 1000)):
                summed = (off[-steps:] + delta[-steps:]).sum(axis=1)
                ref = off[-steps:].sum(axis=1)
                change_mean = (summed-ref).mean()
                change_rms = summed.std()-ref.std()
                records.append(dict(case_id=key, model=model, window=window, steps=steps, off_mean_N=ref.mean(),
                    pred_mean_N=summed.mean(), mean_change_N=change_mean, mean_direction=direction(change_mean),
                    off_rms_N=ref.std(), pred_rms_N=summed.std(), rms_change_N=change_rms,
                    rms_reduction_percent=100*(1-summed.std()/ref.std()), rms_direction=direction(change_rms)))
        cases[key] = dict(rows=n, schedule_sha256=receipt["schedule_sha256"], curves_sha256=files)
    study.write_rows(out/"forecast_metrics.csv", records)
    cli.write_json(out/"prediction_lock.json", dict(started_utc=started, frozen_utc=datetime.now(timezone.utc).isoformat(),
        scope="0.6000 s fixed snapshot, historical matched off, command-only forecasts",
        truth_access="no new CFD actuals or run status were read by this forecast or by its preparer before lock; solver production time not observed",
        score="fixed full/recovery/last100ms, sum absolute force then demean, same-window off; numerical zero within 1e-6 N has no directional claim",
        primary=selected, secondary="event_library", interaction_shrink=shrink, frozen_parent=study.ANCHOR,
        code_sha256={name:data.sha256(cli.ROOT/name) for name in ("flow_control/cli/taskb_rom_forecast.py",
            "flow_control/rom/taskb_signed_kernel.py", "flow_control/cli/taskb_ssnn.py", "flow_control/rom/taskb_ssnn.py")},
        basis_lock_sha256=data.sha256(lockfile), selection_sha256=data.sha256(source/"historical_selection.json"),
        interaction_selection_sha256=data.sha256(source/"interaction_selection.json"),
        metrics_sha256=data.sha256(out/"forecast_metrics.csv"), cases=cases, sealed_read=False, **cli.FLAGS))
    return 0

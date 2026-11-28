"""Task B 双向非周期代理训练与纯指令推理。"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from flow_control.rom import taskb_ssnn as models
from flow_control.rom import taskb_ssnn_data as data

ROOT = Path(__file__).resolve().parents[2]
FLAGS = {"rl_ready": False, "cfd_replacement_accepted": False}
MODELS = ("ssnn", "arx", "pulse")
WEIGHTS = {"arx": "arx.npy", "pulse": "pulse.npy"}


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def reserve_output(path: Path, parser: argparse.ArgumentParser) -> Path:
    out = path.resolve()
    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"输出目录已存在，须指定新目录：{out}")
    return out


def bind_participation(fingerprints: dict, train: list[data.Case], development: list[data.Case]) -> None:
    fingerprints["participation"] = {
        role: [{"case_id": case.case_id, "family_id": case.family_id,
                "scored_steps": int(case.mask.sum())} for case in cases]
        for role, cases in (("fit", train), ("selection", development))
    }


def source_fingerprints() -> dict[str, str]:
    paths = ("scripts/workflow.py", "flow_control/cli/taskb_ssnn.py", "flow_control/rom/taskb_ssnn.py",
             "flow_control/rom/taskb_ssnn_data.py", "flow_control/taskb_ssnn_data.py",
             "starccm/control/control_spec.py")
    return {path: data.sha256(ROOT / path) for path in paths}


def synthetic_dataset(directory: Path, dt: float) -> Path:
    directory.mkdir()
    stride = round(data.DT / dt)
    times = data.model_times(560 * stride, dt)
    initial = np.arange(6) * 55 + 1000
    reference = initial + 95 * np.sin(11 * times[:, None] + np.arange(6))
    ref_path = directory / "off_reference.csv"
    data.write_csv(ref_path, ("physical_time", *data.FORCES), np.column_stack((times, reference)))
    rng = np.random.default_rng(811)
    gain = rng.uniform(120, 260, (6, 6)) * rng.choice([-1, 1], (6, 6))
    specs = [("train", "single", j, sign, width)
             for j in range(6) for sign in (1, -1) for width in (65, 95)]
    specs += [(split, kind, j, sign, width)
              for split, width, jets in (("train", 70, (0, 2, 4)), ("dev", 80, (1, 3, 5)))
              for j in jets for sign in (1, -1) for kind in ("double", "switch")]
    specs += [("dev", "single", j, sign, 52) for j in range(6) for sign in (1, -1)]
    specs += [("dev", "off", 0, 0, 60)]

    def spec(path: Path) -> dict:
        return {"path": path.name, "sha256": data.sha256(path)}

    entries = []
    for i, (split, kind, jet, sign, width) in enumerate(specs):
        n = stride * (width * (2 if kind == "switch" else 1) + 310)
        width *= stride
        u = np.zeros((n, 6))
        u[:width, jet] = sign * (1.43 if width >= 65 * stride else 0.715)
        other = (jet + 2) % 6
        if kind == "double":
            u[:width, other] = sign * 1.43
        if kind == "switch":
            u[width + 10 * stride:2 * width + 10 * stride, other] = sign * 1.43
        actual = models.predict_flow(u, np.full((6, 2), 0.5**(1 / stride)), np.tile([0.97, 0.91], (6, 1)))
        filtered = models.low_pass(actual, np.linspace(0.85, 0.96, 6)**(1 / stride))
        delta = filtered @ gain + 80 * filtered**2
        delta += 24 * (filtered * np.roll(filtered, 2, axis=1)).sum(axis=1, keepdims=True)
        case_id = f"synth_{i:03d}_{kind}"
        schedule, reports = directory / f"{case_id}_cmd.csv", directory / f"{case_id}_reports.csv"
        data.write_csv(schedule, ("t_start", "t_end", *data.COMMANDS),
                       np.column_stack((times[:n] - dt, times[:n], u)))
        data.write_csv(reports, ("physical_time", *data.ACTUAL, *data.FORCES),
                       np.column_stack((times[:n], actual, reference[:n] + delta)))
        entries.append({"case_id": case_id, "split": split, "kind": kind,
                        "schedule": spec(schedule), "reports": spec(reports)})
    path = directory / "dataset.json"
    write_json(path, {"schema": "taskB_ssnn_model_data_v1", "status": "SYNTHETIC",
                      "reference": spec(ref_path), "cases": entries})
    return path


def load_weights(kind: str, path: Path, size: int, dt: float):
    if kind == "ssnn":
        weights = torch.load(path, map_location="cpu", weights_only=True)
        if "base.step_logits" in weights:
            from flow_control.rom.taskb_ssnn_memory import MemorySSNN
            model = MemorySSNN(size, dt / data.DT, weights["readout.weight"].shape[1])
        else:
            model = models.StateSpaceNN(size, dt / data.DT)
        model.load_state_dict(weights)
        return model.eval()
    return np.load(path, allow_pickle=False)


def predict(kind: str, model, metadata: dict, commands: np.ndarray) -> np.ndarray:
    flow = models.predict_flow(commands, np.asarray(metadata["flow_retention"]), np.asarray(metadata["flow_gain"]))
    result = models.predict_normalized(
        kind, model, flow / metadata["input_scale_kg_s"], round(data.DT / metadata["dt_s"])) * metadata["output_scale_n"]
    if not np.isfinite(result).all():
        raise ValueError(f"{kind}: 滚动预测包含非有限值")
    return result


def record_metrics(out: Path, fitted: dict, metadata: dict, development: list[data.Case]) -> dict:
    rows, summary = [], {}
    for kind, model in fitted.items():
        delta = [predict(kind, model, metadata, case.commands) for case in development]
        full_rmse = [np.sqrt(np.mean((predicted - case.delta)**2, axis=0))
                     for predicted, case in zip(delta, development, strict=True)]
        rmse = [np.sqrt(np.mean((predicted[case.mask] - case.delta[case.mask])**2, axis=0))
                for predicted, case in zip(delta, development, strict=True)]
        for predicted, per_region, full, case in zip(delta, rmse, full_rmse, development, strict=True):
            max_error = np.abs(predicted[case.mask] - case.delta[case.mask]).max(axis=0)
            for region, scored, whole, peak_error in zip(data.FORCES, per_region, full, max_error, strict=True):
                rows.append((kind, case.case_id, case.kind, len(case.delta), case.mask.sum(),
                             region, scored, whole, peak_error))
        double_rmse = [r for r, case in zip(rmse, development, strict=True) if case.kind == "double"]
        benchmark = max(development, key=lambda case: len(case.commands))
        elapsed = []
        for _ in range(5):
            start = time.perf_counter_ns()
            predict(kind, model, metadata, benchmark.commands)
            elapsed.append((time.perf_counter_ns() - start) / 1e6)
        summary[kind] = {
            "mean_case_region_rmse_n": float(np.mean(rmse)),
            "full_window_case_region_rmse_n": float(np.mean(full_rmse)),
            "region_rmse_n": dict(zip(data.FORCES, np.mean(rmse, axis=0).tolist(), strict=True)),
            "zero_delta_case_region_rmse_n": models.case_score(
                [np.zeros_like(case.delta[case.mask]) for case in development],
                [case.delta[case.mask] for case in development]),
            "double_case_region_rmse_n": float(np.mean(double_rmse)) if double_rmse else None,
            "double_cases": len(double_rmse),
            "cpu_benchmark": {"case_id": benchmark.case_id, "steps": len(benchmark.commands),
                              "steady_ms": elapsed, "steady_median_ms": float(np.median(elapsed)),
                              "boundary": "command_to_flow_and_full_delta_rollout_excluding_csv_and_weight_load"},
        }
    with (out / "development_metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("model", "case_id", "kind", "steps", "scored_steps", "region", "rmse_n",
                         "full_window_rmse_n", "max_abs_error_n"))
        writer.writerows(rows)
    return summary


def train_dataset(out: Path, source: Path, *, synthetic: bool, dt: float) -> None:
    code = source_fingerprints()
    if synthetic:
        cases, reference_path, fingerprints = data.load_synthetic_dataset(source, dt)
        reference = data.read_reference(reference_path, dt)
    else:
        cases, reference, fingerprints = data.load_released_dataset(source, dt)
    train = [case for case in cases if case.split == "train" and case.mask.any()]
    development = [case for case in cases if case.split == "dev" and case.mask.any()]
    masked_out = [case.case_id for case in cases if not case.mask.any()]
    if not train or not development:
        raise ValueError("训练和开发集都需要有可评分的工况")
    if not synthetic:
        bind_participation(fingerprints, train, development)
    stride = round(data.DT / dt)
    retention, gains, flow_audit = models.fit_flow(train, dt / data.DT)
    train_flow = [models.predict_flow(case.commands, retention, gains) for case in train]
    train_masks = [case.mask for case in train]
    dev_masks = [case.mask for case in development]
    x_scale = models.balanced_rms([x[mask] for x, mask in zip(train_flow, train_masks, strict=True)], 0.05)
    y_scale = models.balanced_rms([case.delta[case.mask] for case in train], 1.0)
    train_u = [x / x_scale for x in train_flow]
    train_y = [case.delta / y_scale for case in train]
    dev_u = [models.predict_flow(case.commands, retention, gains) / x_scale for case in development]
    dev_y = [case.delta / y_scale for case in development]
    metadata = {"dt_s": dt, "input_scale_kg_s": x_scale.tolist(), "output_scale_n": y_scale.tolist(),
                "flow_retention": retention.tolist(), "flow_gain": gains.tolist()}
    write_json(out / "preprocessing.json", metadata)
    write_json(out / "flow_fit.json", dict(zip(data.COMMANDS, flow_audit, strict=True)))
    arx, arx_audit = models.fit_arx(train_u, train_y, train_masks, stride)
    write_json(out / "arx_fit.json", arx_audit)
    pulse = models.fit_pulses(train, train_u, train_y, stride)
    np.save(out / WEIGHTS["arx"], arx)
    np.save(out / WEIGHTS["pulse"], pulse)

    trials = []
    epochs = (12 if stride > 1 else models.SMOKE_EPOCHS) if synthetic else models.EPOCHS
    for size in models.STATE_SIZES:
        for seed in models.SEEDS:
            weights, trial = models.fit_ssnn(train_u, train_y, dev_u, dev_y, train_masks=train_masks,
                                           dev_masks=dev_masks, size=size, seed=seed, epochs=epochs, dt_ratio=dt / data.DT)
            trial["weights"] = f"ssnn_state{size}_seed{seed}.pt"
            torch.save(weights, out / trial["weights"])
            trials.append(trial)
            print(f"state={size} seed={seed} best_epoch={trial['best_epoch']} "
                  f"dev_normalized_rmse={trial['dev_normalized_rmse']:.6f}", flush=True)
    medians = {
        size: float(np.median([trial["dev_normalized_rmse"] for trial in trials if trial["state_size"] == size]))
        for size in models.STATE_SIZES
    }
    size = min(medians, key=lambda key: (medians[key], key))
    selected = min((t for t in trials if t["state_size"] == size),
                   key=lambda t: (t["dev_normalized_rmse"], t["seed"]))
    weights = {"ssnn": selected["weights"], **WEIGHTS}
    write_json(out / "selection.json", {"state_size_median_scores": medians, "selected_size": size,
                                       "selected_seed": selected["seed"], "trials": trials})
    fitted = {kind: load_weights(kind, out / path, size, dt) for kind, path in weights.items()}
    summary = record_metrics(out, fitted, metadata, development)
    write_json(out / "development_summary.json", {"models": summary, "train_cases": len(train),
                "development_cases": len(development), "fully_masked_cases": masked_out, **FLAGS})
    data.write_csv(out / "off_reference.csv", ("physical_time", *data.FORCES),
                   np.column_stack((data.model_times(len(reference), dt), reference)))
    locked = [*(trial["weights"] for trial in trials), *WEIGHTS.values(), "off_reference.csv", "preprocessing.json", "selection.json",
              "development_metrics.csv", "development_summary.json", "flow_fit.json", "arx_fit.json"]
    if source_fingerprints() != code:
        raise ValueError("训练期间源代码指纹发生变化，无法冻结本次权重")
    freeze = {
        "schema": "taskB_ssnn_freeze_v1",
        "status": "SYNTHETIC_SMOKE_ONLY" if synthetic else "TRAIN_DEV_FROZEN",
        "dataset": fingerprints, "code": code,
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "software": {"python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__)},
        "cpu": {"host": platform.node(), "machine": platform.machine(), "torch_threads": torch.get_num_threads(),
                "blas_env": {key: os.environ.get(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}},
        "models": weights, "state_size": size, "seed": selected["seed"],
        "files": {name: data.sha256(out / name) for name in locked},
        "contract": {"start_s": data.START, "dt_s": dt, "solver_dt_s": data.SOLVER_DT,
                     "sampling": "right_endpoint", "command_columns": data.COMMANDS,
                     "delta_columns": data.DELTAS, "absolute_columns": data.FORCES,
                     "initial_state": "zero per rollout; reference uses matching physical time",
                     "masks": "full causal rollout; fitting and scoring use released loss mask",
                     "command_alignment": "native actions, or constant hold from 1 ms; 1 ms models reject sub-grid switches"},
        "selection": {"state_sizes": models.STATE_SIZES, "hidden": models.HIDDEN, "seeds": models.SEEDS,
                      "epochs": epochs, "lr": models.LEARNING_RATE, "window_steps": models.WINDOW * stride,
                      "score": "mean over cases and regions of full-rollout masked training-RMS-normalized RMSE",
                      "checkpoint": "minimum dev score; earliest epoch on ties",
                      "architecture": "minimum median dev score across fixed seeds; smaller size on ties",
                      "weights": "best dev checkpoint in winning architecture; smaller seed on ties",
                      "input_delay_steps": models.delays(stride).tolist(),
                      "arx": {"output_lags": models.OUTPUT_LAGS, "ridge": models.ARX_RIDGE,
                              "max_pole_at_1ms": models.ARX_MAX_POLE_AT_1MS},
                      "pulse": {"ridge": models.PULSE_RIDGE, "fit": "training single-jet sign-specific only"}},
        **FLAGS,
    }
    write_json(out / "freeze_manifest.json", freeze)


def run_predict(model_dir: Path, kind: str, schedule: Path, output: Path) -> None:
    start = time.perf_counter_ns()
    freeze = json.loads((model_dir / "freeze_manifest.json").read_text())
    if freeze.get("schema") != "taskB_ssnn_freeze_v1":
        raise ValueError("冻结清单版本不符")
    required = (freeze["models"][kind], "off_reference.csv", "preprocessing.json")
    for name in required:
        if Path(name).name != name or data.sha256(model_dir / name) != freeze["files"][name]:
            raise ValueError(f"冻结文件指纹不符: {name}")
    dt = freeze["contract"]["dt_s"]
    if dt not in (data.SOLVER_DT, data.DT):
        raise ValueError("冻结模型时间步不受支持")
    command_hash = data.sha256(schedule)
    commands = data.read_commands(schedule, dt)
    reference = data.read_reference(model_dir / "off_reference.csv", dt)
    if len(commands) > len(reference):
        raise ValueError("指令超出冻结全关参考时间覆盖")
    model = load_weights(kind, model_dir / required[0], freeze["state_size"], dt)
    metadata = json.loads((model_dir / "preprocessing.json").read_text())
    if metadata["dt_s"] != dt:
        raise ValueError("冻结清单与预处理时间步不一致")
    delta = predict(kind, model, metadata, commands)
    absolute = reference[:len(delta)] + delta
    output.mkdir(parents=True, exist_ok=False)
    path = output / "predictions.csv"
    data.write_csv(path, ("physical_time", *data.DELTAS, *data.FORCES),
                   np.column_stack((data.model_times(len(delta), dt), delta, absolute)))
    write_json(output / "prediction_manifest.json", {
        "model": kind, "source_freeze_sha256": data.sha256(model_dir / "freeze_manifest.json"),
        "command_sha256": command_hash, "output_sha256": data.sha256(path), "rows": len(delta),
        "cpu_elapsed_ms": (time.perf_counter_ns() - start) / 1e6, **FLAGS,
    })


def train_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true")
    mode.add_argument("--data-dir", type=Path, help="A 正式放行的训练与开发数据目录")
    parser.add_argument("--dt", type=float, choices=(data.SOLVER_DT, data.DT))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.data_dir is not None:
        contract = json.loads((args.data_dir / "data_contract.json").read_text())
        if contract.get("status") != "released":
            parser.error("A 的数据目录尚未正式放行")
    dt = args.dt or data.SOLVER_DT
    out = reserve_output(args.output_dir, parser)
    manifest = synthetic_dataset(out / "synthetic_data", dt) if args.synthetic else args.data_dir.resolve()
    train_dataset(out, manifest, synthetic=args.synthetic, dt=dt)
    return 0


def predict_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    run_predict(args.model_dir, args.model, args.schedule, args.output_dir)
    return 0

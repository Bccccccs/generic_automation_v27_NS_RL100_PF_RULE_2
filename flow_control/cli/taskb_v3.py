"""Prepare, fit, freeze, and independently replay Task B v3 residual heads."""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from flow_control.cli import taskb_ssnn as cli
from flow_control.rom import taskb_b56 as flow
from flow_control.rom import taskb_ssnn_data as data
from flow_control.rom import taskb_v3_residual as rom
from flow_control.rom.taskb_ssnn_damped import DampedMemorySSNN
from flow_control.taskb_ssnn_data import validate_split_manifest

SCHEMA = "taskB_v3_residual_freeze_v1"
BACKBONE = "learned_original_seed29.pt"
BASE_SHA = "7da207b5aaef59b89771e0b232f1459342be6500055e58f53525ac96d8c9ec8b"
SPLIT_SHA = "648dba17e53666b99e10379fc501843ec69d602e7f71c8e61b6fc9bd93f535b2"
DT = data.SOLVER_DT
BATCH = 5
LEARNING_RATE = 0.007
TARGET_SECONDS = 24


def read_json(path):
    return json.loads(path.read_text())


def code_hashes():
    names = ("scripts/workflow.py", "flow_control/cli/taskb_v3.py", "flow_control/rom/taskb_v3_residual.py",
             "flow_control/rom/taskb_ssnn_damped.py", "flow_control/rom/taskb_ssnn_memory.py",
             "flow_control/rom/taskb_ssnn.py", "flow_control/rom/taskb_ssnn_data.py",
             "flow_control/rom/taskb_b56.py", "flow_control/taskb_ssnn_data.py")
    return {name: data.sha256(cli.ROOT / name) for name in names}


def load_backbone(path):
    weights = torch.load(path, map_location="cpu", weights_only=True)
    size = weights["base.step_logits"].numel()
    model = DampedMemorySSNN(size, DT / data.DT, weights["readout.weight"].shape[1])
    model.load_state_dict(weights)
    model.requires_grad_(False)
    return model.eval()


def verify_source(source, baseline):
    frozen = baseline / "freeze_manifest.json"
    if data.sha256(frozen) != BASE_SHA:
        raise ValueError("需要指定的 v2 首轮冻结包")
    old = read_json(frozen)
    if old["models"]["ssnn"] != BACKBONE or old["dataset"]["split_manifest"]["sha256"] != SPLIT_SHA:
        raise ValueError("旧模型权重或划分不符")
    for name in (BACKBONE, "preprocessing.json", "off_reference.csv"):
        if data.sha256(baseline / name) != old["files"][name]:
            raise ValueError(f"旧模型冻结文件指纹不符 {name}")
    rows = validate_split_manifest(source)
    if sum(row["split"] == "sealed" for row in rows) != 22:
        raise ValueError("封存工况数变化")
    cases, reference, dataset = data.load_released_dataset(source, DT, provisional=True)
    train = [c for c in cases if c.split == "train" and c.mask.any()]
    dev = [c for c in cases if c.split == "dev" and c.mask.any()]
    cli.bind_participation(dataset, train, dev)
    source_old = old["dataset"]
    contract = dataset["contract"]
    if ((len(train), len(dev)) != (50, 10) or dataset["participation"] != source_old["participation"]
            or dataset["split_manifest"]["sha256"] != SPLIT_SHA
            or dataset["dataset_manifest"]["sha256"] != source_old["dataset_manifest"]["sha256"]
            or contract["initial_snapshot_sha256"] != source_old["contract"]["initial_snapshot_sha256"]
            or not np.array_equal(reference, data.read_reference(baseline / "off_reference.csv", DT))):
        raise ValueError("训练名单、时钟、划分或全关参考与冻结主干不符")
    prior = Path(source_old["dataset_manifest"]["path"]).parent
    for name, digest in source_old["inputs"].items():
        path = Path(name)
        if path.suffix == ".npz":
            current = str((source / path.relative_to(prior)).resolve())
            if dataset["inputs"].get(current) != digest:
                raise ValueError(f"原生训练或开发轨迹指纹不符 {path.name}")
    by_id = {row["case_id"]: row for row in rows}
    for case in (*train, *dev):
        row = by_id[case.case_id]
        length = len(case.mask)
        if (length != int(row["planned_steps"]) or case.family_id != row["family_id"]
                or not np.array_equal(case.mask, np.arange(length) >= int(row["prefix_masked_steps"]))):
            raise ValueError(f"工况步数或掩码有误 {case.case_id}")
    dataset["data_dir"] = str(source)
    return train, dev, reference, dataset


def command_inputs(commands, mapping):
    return rom.features(flow.command_flow(commands, mapping))


def cache_trajectories(out, train, dev, baseline, mapping):
    cases = [*train, *dev]
    n = max(len(c.mask) for c in cases)
    x = np.zeros((len(cases), n, 48), dtype=np.float32)
    gate = np.zeros((len(cases), n), dtype=np.float32)
    residual = np.zeros((len(cases), n, 6), dtype=np.float32)
    mask = np.zeros((len(cases), n), dtype=bool)
    commands = out / "development_commands"
    commands.mkdir()
    for i, case in enumerate(cases):
        size = len(case.mask)
        x[i, :size], gate[i, :size] = command_inputs(case.commands, mapping)
        point = cli.predict("ssnn", baseline, mapping, case.commands)
        residual[i, :size] = case.delta - point
        mask[i, :size] = case.mask
        if case.split == "dev":
            times = data.model_times(size, DT)
            data.write_csv(commands / (case.case_id + ".csv"), ("t_start", "t_end", *data.COMMANDS),
                           np.column_stack((times - DT, times, case.commands)))
    scale = np.maximum(np.sqrt(np.mean(residual[:len(train)][mask[:len(train)]]**2, axis=0)), 1)
    payload = {"features": x, "gate": gate, "residual_n": residual, "mask": mask, "output_scale_n": scale,
               "case_ids": [c.case_id for c in cases], "family_ids": [c.family_id for c in cases],
               "lengths": [len(c.mask) for c in cases], "fit_cases": len(train)}
    np.savez(out / "residual_cache.npz", **payload)
    return {key: torch.from_numpy(value) if isinstance(value, np.ndarray) else value for key, value in payload.items()}


def tensors(cache):
    return cache["features"], cache["gate"], cache["residual_n"] / cache["output_scale_n"], cache["mask"]


def gradient_epoch(head, opt, arrays, indices):
    x, g, r, mask = arrays
    scores = []
    for start in range(0, len(indices), BATCH):
        i = indices[start:start + BATCH]
        obj = rom.objective(head.moments(x[i], g[i]), r[i], mask[i], g[i])
        opt.zero_grad(set_to_none=True)
        obj[0].backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0, error_if_nonfinite=True)
        opt.step()
        scores.append([float(loss.detach()) for loss in obj])
    return np.mean(scores, axis=0).tolist()


@torch.no_grad()
def case_scores(head, sigma, arrays, indices, case_ids):
    x, g, r, mask = arrays
    result = []
    for k in indices:
        i = slice(k, k + 1)
        m = head.moments(x[i], g[i]) if head is not None else rom.white_moments(g[i], sigma)
        cost, point, lag = rom.objective(m, r[i], mask[i], g[i])
        result.append({"case_id": case_ids[k], "joint_score": float(cost),
                       "marginal_nll": float(point), "increment_nll": float(lag)})
    return result


def prepare(out, source, baseline):
    train, dev, _, ds = verify_source(source, baseline)
    plan = {
        "cohort": {"train": 50, "development": 10, "sealed_labels_read": False},
        "dt_s": DT, "backbone_sha256": BASE_SHA, "split_manifest_sha256": SPLIT_SHA,
        "arms": rom.ARMS, "paired_fit_seeds": rom.SEEDS, "particle_seed": rom.PARTICLE_SEED,
        "particles": rom.PARTICLES, "objective": "0.5 marginal 6D NLL + 0.5 average increment 6D NLL",
        "lags_native_steps": rom.LAGS, "score_stride_native_steps": rom.STRIDE,
        "loss": "Raw native causal covariance; training likelihood subsampled at integer 1ms right ends. "
                "Both increment ends require enabled mask and activation. Only the provisional fit partition updates weights.",
        "selection": "Evaluate each 4 epochs and last; lowest equal-case development objective, earliest exact tie. "
                     "Rank paired seed averages versus white; white wins exact ties. Winning arm uses its better seed.",
        "timing": "Two complete training-only epochs; common budget floor(24s/time_per_epoch) bounded 16–40. "
                  "Pilot weights discarded.",
        "deterministic_correction": "Train if training family centroid RMS exceeds 30 N. "
                                    "No-intercept ridge fit, alpha=0.10; wave/trajectory-mean weights 0.65/0.35. "
                                    "Leave-family-out diagnostics only, not used to fit probabilities. "
                                    "Report original and corrected point forecasts separately. "
                                    "Candidate eligible only if training LOO and development mean MAE both improve with <=1% waveform RMSE regression.",
        "early_stop": "No early stop; same epoch budget for all fitted arms.",
        "causal_support": "Physical zero initial state. Smooth innovation gate with zero before initial excitation and positive tail.",
        "code": code_hashes(), **cli.FLAGS,
    }
    cli.write_json(out / "study_plan.json", plan)
    cli.write_json(out / "dataset_receipt.json", ds)
    for name in (BACKBONE, "preprocessing.json", "off_reference.csv"):
        shutil.copyfile(baseline / name, out / name)
    mapping = read_json(out / "preprocessing.json")
    base = load_backbone(out / BACKBONE)
    cache = cache_trajectories(out, train, dev, base, mapping)
    arrays = tensors(cache)
    n = len(train)
    sigma = rom.white_sigma(arrays[2][:n], arrays[1][:n], arrays[3][:n])
    torch.save({"sigma": sigma}, out / "white.pt")
    white = case_scores(None, sigma, arrays, range(n, len(cache["case_ids"])), cache["case_ids"])
    cli.write_json(out / "white_development.json", white)

    torch.manual_seed(rom.SEEDS[0])
    pilot = rom.ResidualHead("colored_adaptive")
    opt = torch.optim.Adam(pilot.parameters(), lr=LEARNING_RATE)
    rng = np.random.default_rng(rom.SEEDS[0])
    started = time.perf_counter()
    for _ in range(2):
        gradient_epoch(pilot, opt, arrays, rng.permutation(n))
    per_epoch = (time.perf_counter() - started) / 2
    info = {"cpu_threads": 1, "training_only_seconds_per_epoch": per_epoch, "pilot_epochs": 2,
            "common_epochs": int(np.clip(int(TARGET_SECONDS / per_epoch), 16, 40)),
            "pilot_weights_discarded": True, "sha256_cache": data.sha256(out / "residual_cache.npz"),
            "plan_sha256": data.sha256(out / "study_plan.json"),
            "dataset_receipt_sha256": data.sha256(out / "dataset_receipt.json")}
    cli.write_json(out / "timing_pilot.json", info)
    print(info, flush=True)


def read_cache(root):
    perf = read_json(root / "timing_pilot.json")
    plan = read_json(root / "study_plan.json")
    if (perf["plan_sha256"] != data.sha256(root / "study_plan.json")
            or perf["sha256_cache"] != data.sha256(root / "residual_cache.npz")
            or perf["dataset_receipt_sha256"] != data.sha256(root / "dataset_receipt.json")
            or plan["code"] != code_hashes()):
        raise ValueError("准备阶段证据或代码变动")
    with np.load(root / "residual_cache.npz", allow_pickle=False) as loaded:
        cache = {key: loaded[key] for key in loaded.files}
    cache["fit_cases"] = int(cache["fit_cases"])
    cache["case_ids"] = cache["case_ids"].tolist()
    return {key: torch.from_numpy(value) if isinstance(value, np.ndarray) and value.dtype.kind != "U" else value
            for key, value in cache.items()}, perf, plan


def fit(root, arm, seed):
    cache, perf, _ = read_cache(root)
    out = root / f"{arm}_seed{seed}"
    out.mkdir(exist_ok=False)
    arrays = tensors(cache)
    n = cache["fit_cases"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    head = rom.ResidualHead(arm)
    opt = torch.optim.Adam(head.parameters(), lr=LEARNING_RATE)
    lowest = float("inf")
    started = time.perf_counter()
    with (out / "training_log.jsonl").open("x") as log:
        for k in range(1, perf["common_epochs"] + 1):
            train = gradient_epoch(head, opt, arrays, rng.permutation(n))
            diagnostics = {"epoch": k, "fit_joint_score": train[0], "fit_marginal_nll": train[1],
                           "fit_increment_nll": train[2]}
            if k % 4 == 0 or k == perf["common_epochs"]:
                cases = case_scores(head, None, arrays, range(n, len(cache["case_ids"])), cache["case_ids"])
                score = float(np.mean([r["joint_score"] for r in cases]))
                diagnostics["development_joint_score"] = score
                if score < lowest:
                    lowest, best_epoch = score, k
                    best, best_cases = copy.deepcopy(head.state_dict()), cases
            log.write(json.dumps(diagnostics, allow_nan=False) + "\n")
            log.flush()
    path = out / "head.pt"
    torch.save(best, path)
    head.load_state_dict(best)
    with torch.no_grad():
        rho, phase = head.poles()
        entry = {"arm": arm, "seed": seed, "development_joint_score": lowest,
                 "selected_epoch": best_epoch, "epochs": perf["common_epochs"],
                 "fit_updates": perf["common_epochs"] * ((n + BATCH - 1) // BATCH),
                 "weight_sha256": data.sha256(path), "parameter_count": sum(p.numel() for p in head.parameters()),
                 "pole_radii": rho.tolist(), "oscillation_hz": (phase / (2 * np.pi * DT)).tolist(),
                 "development_cases": best_cases, "cpu_wall_s": time.perf_counter() - started}
    cli.write_json(out / "summary.json", entry)
    print(arm, seed, lowest, best_epoch, entry["cpu_wall_s"], flush=True)


def fit_delay(cache):
    """Fit a separate no-intercept ridge, retaining the frozen ANN point baseline."""
    n = cache["fit_cases"]
    mask = cache["mask"].numpy()
    features = cache["features"].numpy().astype(np.float64)
    target = cache["residual_n"].numpy().astype(np.float64)
    families = cache["family_ids"]
    groups = {f: [i for i in range(n) if families[i] == f] for f in sorted(set(families[:n]))}
    family_means = np.array([np.mean([target[i][mask[i]].mean(0) for i in group], axis=0)
                             for group in groups.values()])
    bias = float(np.sqrt(np.mean(family_means**2)))
    report = {"training_family_centroid_rms_N": bias, "training_family_count": len(groups),
              "trigger_rms_N": 30, "eligible": False}
    if bias <= 30:
        return None, report
    gram, rhs = [], []
    for i in range(n):
        v, y = features[i][mask[i]], target[i][mask[i]]
        average, residual = v.mean(0), y.mean(0)
        gram.append(0.65 * (v[::10].T @ v[::10]) / len(v[::10]) + 0.35 * np.outer(average, average))
        rhs.append(0.65 * (v[::10].T @ y[::10]) / len(v[::10]) + 0.35 * np.outer(average, residual))

    def solve(use):
        use = list(use)
        return np.linalg.solve(np.mean([gram[i] for i in use], axis=0) + 0.10 * np.eye(features.shape[-1]),
                               np.mean([rhs[i] for i in use], axis=0))

    def paired_score(pairs, *, sum_regions):
        out = []
        for i, w in pairs:
            length = int(cache["lengths"][i])
            y = target[i, :length]
            error = y - features[i, :length] @ w
            paired_means = [(e.sum(1).mean() if sum_regions else np.abs(e[mask[i, :length]].mean(0)).mean())
                            for e in (y, error)]
            out.append([abs(paired_means[0]), abs(paired_means[1]),
                        np.sqrt((y[mask[i, :length]]**2).mean(0)).mean(),
                        np.sqrt((error[mask[i, :length]]**2).mean(0)).mean()])
        return dict(zip(("base_mean_mae_N", "corrected_mean_mae_N", "base_masked_rmse_N",
                         "corrected_masked_rmse_N"), np.mean(out, axis=0).tolist(), strict=True))

    loo = []
    for group in groups.values():
        coefficients = solve(i for i in range(n) if i not in group)
        loo.extend((i, coefficients) for i in group)
    validation = paired_score(loo, sum_regions=False)
    weights = solve(range(n))
    development = paired_score(((i, weights) for i in range(n, len(target))), sum_regions=True)
    decision = all(r["corrected_mean_mae_N"] < r["base_mean_mae_N"] and
                   r["corrected_masked_rmse_N"] <= 1.01 * r["base_masked_rmse_N"] for r in (validation, development))
    report.update(leave_one_training_family_out=validation, development=development,
                  eligible=decision, parameters=weights.size, ridge=0.10)
    return weights, report


def freeze(root):
    cache, perf, plan = read_cache(root)
    freeze_path = root / "freeze_manifest.json"
    if freeze_path.exists():
        raise FileExistsError(f"已有冻结包 {freeze_path}")
    ds = read_json(root / "dataset_receipt.json")
    white = read_json(root / "white_development.json")
    candidates = {"white": {"arm": "white", "weights": "white.pt",
                            "development_joint_score": float(np.mean([r["joint_score"] for r in white]))}}
    arm_scores = {"white": candidates["white"]["development_joint_score"]}
    for arm in rom.ARMS:
        pair = []
        for seed in rom.SEEDS:
            key = f"{arm}_seed{seed}"
            row = read_json(root / key / "summary.json")
            path = root / key / "head.pt"
            if row["weight_sha256"] != data.sha256(path) or row["epochs"] != perf["common_epochs"]:
                raise ValueError(f"候选冻结记录不符 {key}")
            candidates[key] = {"arm": arm, "weights": str(path.relative_to(root)), **row}
            pair.append(row["development_joint_score"])
        arm_scores[arm] = float(np.mean(pair))
    best_arm = min(arm_scores, key=arm_scores.get)
    chosen = min((key for key, row in candidates.items() if row["arm"] == best_arm),
                 key=lambda key: candidates[key]["development_joint_score"])
    w, delay = fit_delay(cache)
    if w is not None:
        np.save(root / "det_delay.npy", w)
        candidates["det_delay"] = {"arm": "det_delay", "weights": "det_delay.npy", "eligible": delay["eligible"]}
    cli.write_json(root / "deterministic_delay.json", delay)
    cli.write_json(root / "selection.json", {"champion": chosen, "arm_paired_mean": arm_scores, "candidates": candidates,
                                             "development_used_for_selection": True, **cli.FLAGS})
    files = [BACKBONE, "preprocessing.json", "off_reference.csv", "study_plan.json", "timing_pilot.json",
             "dataset_receipt.json", "selection.json", "deterministic_delay.json", "white_development.json"]
    files += [row["weights"] for row in candidates.values()]
    files += [str(p.relative_to(root)) for p in sorted(root.glob("*_seed*/*.json*"))]
    files += [str(p.relative_to(root)) for p in sorted((root / "development_commands").glob("*.csv"))]
    members = {key: candidates[key] for key in candidates}
    output_scale = cache["output_scale_n"].tolist()
    cli.write_json(freeze_path, {"schema": SCHEMA, "status": "PROVISIONAL_TRAIN_DEV", "dataset": ds,
                                 "code": plan["code"], "champion": chosen, "candidates": members,
                                 "files": {name: data.sha256(root / name) for name in files},
                                 "contract": {"start_s": data.START, "dt_s": DT, "sampling": "right_endpoint",
                                              "command_columns": data.COMMANDS, "delta_columns": data.DELTAS,
                                              "absolute_columns": data.FORCES, "particle_axes": ["particle", "time", "region"],
                                              "mean_forecast": "deterministic expectation; probabilities never shift it",
                                              "particle_seed": rom.PARTICLE_SEED, "particles": rom.PARTICLES},
                                 "output_scale_n": output_scale, "source_backbone_freeze_sha256": BASE_SHA, **cli.FLAGS})
    print("Frozen:", chosen, arm_scores, delay, flush=True)


def probability(root, frozen, candidate, commands, seed):
    spec = frozen["candidates"][candidate]
    backbone = frozen.get("backbone_weights", BACKBONE)
    for file in (backbone, "preprocessing.json", "off_reference.csv", spec["weights"]):
        if data.sha256(root / file) != frozen["files"][file]:
            raise ValueError(f"冻结文件指纹不符 {file}")
    mapping = read_json(root / "preprocessing.json")
    base = load_backbone(root / backbone)
    mean = cli.predict("ssnn", base, mapping, commands)
    x, gate = command_inputs(commands, mapping)
    file = root / spec["weights"]
    kind = spec["arm"]
    if kind == "det_delay":
        mean = mean + x.astype(np.float64) @ np.load(file, allow_pickle=False)
        particles = np.broadcast_to(mean.astype(np.float32), (rom.PARTICLES, *mean.shape)).copy()
    else:
        state = torch.load(file, map_location="cpu", weights_only=True)
        head = None
        sigma = None
        if kind == "white":
            sigma = state["sigma"].numpy()
        else:
            head = rom.ResidualHead(kind)
            head.load_state_dict(state)
            head.eval()
        scale = np.asarray(frozen["output_scale_n"], dtype=np.float32)
        particles = rom.draw(head, sigma, x, gate, seed=seed)
        particles *= scale
        particles += mean.astype(np.float32)
    if not np.isfinite(particles).all():
        raise ValueError("概率粒子出现非有限值")
    return mean, particles


def run_predict(model_dir, candidate, schedule, output, seed):
    frozen_path = model_dir / "freeze_manifest.json"
    frozen = read_json(frozen_path)
    if frozen["schema"] != SCHEMA:
        raise ValueError("冻结概率模型合同不符")
    key = candidate or frozen["champion"]
    start = time.perf_counter()
    commands = data.read_commands(schedule, DT)
    ref = data.read_reference(model_dir / "off_reference.csv", DT)
    n = len(commands)
    if len(ref) < n:
        raise ValueError("共同全关参考时长不足")
    mean, samples = probability(model_dir, frozen, key, commands, seed)
    quantile_levels = np.array([.025, .10, .25, .50, .75, .90, .975])
    quantiles = np.quantile(samples, quantile_levels, axis=0)
    times = data.model_times(n, DT)
    output.mkdir(parents=True, exist_ok=False)
    path = output / "predictions.csv"
    data.write_csv(path, ("physical_time", *data.DELTAS, *data.FORCES),
                   np.column_stack((times, mean, ref[:n] + mean)))
    payload = output / "particles.npz"
    np.savez(payload, physical_time=times, particles_delta_n=samples, mean_delta_n=mean,
             particle_mean_delta_n=samples.mean(0, dtype=np.float64), quantile_levels=quantile_levels,
             quantiles_delta_n=quantiles, reference_fz_n=ref[:n], seed=seed)
    cli.write_json(output / "prediction_manifest.json", {"model": key, "source_freeze_sha256": data.sha256(frozen_path),
                   "command_sha256": data.sha256(schedule), "output_sha256": data.sha256(path),
                   "particles_sha256": data.sha256(payload), "rows": n, "particles": rom.PARTICLES,
                   "seed": seed, "cpu_elapsed_ms": (time.perf_counter() - start) * 1000, **cli.FLAGS})


def train_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "fit", "freeze"), required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--arm", choices=rom.ARMS)
    parser.add_argument("--seed", type=int, choices=rom.SEEDS)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = args.output_dir.resolve()
    if args.stage == "prepare":
        if args.data_dir is None or args.baseline is None:
            parser.error("准备需要训练数据目录及 v2 基线")
        prepare(cli.reserve_output(root, parser), args.data_dir.resolve(), args.baseline.resolve())
    elif args.stage == "fit":
        if args.arm is None or args.seed is None:
            parser.error("拟合需要指定 arm 和 seed")
        fit(root, args.arm, args.seed)
    else:
        freeze(root)
    return 0


def predict_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model-dir", "schedule", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--candidate")
    parser.add_argument("--seed", type=int, default=rom.PARTICLE_SEED)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    run_predict(args.model_dir.resolve(), args.candidate, args.schedule, args.output_dir, args.seed)
    return 0

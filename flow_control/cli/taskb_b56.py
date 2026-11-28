"""Train and replay the provisional Task B native-step B56 ensemble."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from flow_control.cli import taskb_ssnn as ssnn
from flow_control.rom import taskb_b56 as b56, taskb_ssnn_data as data
from flow_control.rom.probabilistic_rom import ProbabilisticEnsembleROM
from flow_control.taskb_ssnn_data import validate_split_manifest

SPLIT_SHA = "648dba17e53666b99e10379fc501843ec69d602e7f71c8e61b6fc9bd93f535b2"
THREADS = 2
TARGET_SECONDS = 85
SCHEMA = "taskB_b56_native_freeze_v1"


def source_fingerprints():
    paths = ("scripts/workflow.py", "flow_control/cli/taskb_b56.py", "flow_control/rom/taskb_b56.py",
             "flow_control/rom/probabilistic_rom.py", "flow_control/rom/probabilistic_data.py",
             "flow_control/rom/taskb_ssnn.py", "flow_control/rom/taskb_ssnn_data.py",
             "flow_control/cli/taskb_ssnn.py", "flow_control/rom/taskb_ssnn_memory.py",
             "flow_control/taskb_ssnn_data.py", "starccm/control/control_spec.py")
    return {path: data.sha256(ssnn.ROOT / path) for path in paths}


def read_json(path):
    return json.loads(path.read_text())


def verified_cohort(root, release, baseline):
    release_contract = read_json(release / "data_contract.json")
    if release_contract["split_manifest_sha256"] != SPLIT_SHA:
        raise ValueError("A 发布的划分指纹不等于本轮授权指纹")
    rows = validate_split_manifest(release)
    for name in ("split_manifest.csv", "dataset_manifest.csv"):
        if data.sha256(root / name) != data.sha256(release / name):
            raise ValueError(f"训练数据与 A 公布的元数据不同 {name}")
    frozen_path = baseline / "freeze_manifest.json"
    freeze = read_json(frozen_path)
    if (freeze["status"] != "PROVISIONAL_TRAIN_DEV" or freeze["models"] != {"ssnn": "memory_width96.pt"}
            or freeze["contract"] != {"dt_s": b56.DT, "start_s": data.START}
            or freeze["dataset"]["split_manifest"]["sha256"] != SPLIT_SHA):
        raise ValueError("要求使用指定的原生步长 memory_width96 SS-NN")
    for name, digest in freeze["files"].items():
        if Path(name).name != name or data.sha256(baseline / name) != digest:
            raise ValueError(f"SS-NN 冻结文件不符 {name}")
    cases, reference, fingerprints = data.load_released_dataset(root, b56.DT, provisional=True)
    train = [c for c in cases if c.split == "train" and c.mask.any()]
    dev = [c for c in cases if c.split == "dev" and c.mask.any()]
    ssnn.bind_participation(fingerprints, train, dev)
    if ((len(train), len(dev)) != (50, 10) or fingerprints["contract"] != freeze["dataset"]["contract"]
            or fingerprints["participation"] != freeze["dataset"]["participation"]
            or fingerprints["inputs"] != freeze["dataset"]["inputs"]):
        raise ValueError("真实训练、开发工况或标签指纹与 SS-NN 不一致")
    by_id = {row["case_id"]: row for row in rows}
    for case in (*train, *dev):
        row = by_id[case.case_id]
        n = len(case.mask)
        prefix = int(row["prefix_masked_steps"])
        if (case.family_id != row["family_id"] or n != int(row["planned_steps"])
                or abs(data.model_times(n, b56.DT)[-1] - float(row["planned_end_s"])) > data.TIME_ATOL
                or not np.array_equal(case.mask, np.arange(n) >= prefix)
                or int(case.mask.sum()) != int(row["scored_steps"]) or n % b56.HORIZON):
            raise ValueError(f"{case.case_id}: 时钟、家族或计分掩码有误")
    if sum(row["split"] == "sealed" for row in rows) != 22:
        raise ValueError("封存工况数量不符")
    if not np.array_equal(reference, data.read_reference(baseline / "off_reference.csv", b56.DT)):
        raise ValueError("共同全关参考与 SS-NN 冻结参考不完全相同")
    fingerprints["split_release"] = {"directory": str(release),
                                     "data_contract_sha256": data.sha256(release / "data_contract.json")}
    return train, dev, reference, fingerprints, freeze, data.sha256(frozen_path)


def pilot_budget(scaler, train, pool):
    pilot = b56.new_model(scaler, seeds=(b56.SEEDS[0],))
    member = pilot.members[0]
    rng = np.random.default_rng(493)
    indices = rng.choice(len(pool), size=4 * b56.BATCH, replace=False)
    optimizer = b56.optimizer_for(member)
    warmup = b56.optimization_epoch(pilot, member, optimizer, train, pool, indices, rng)
    start = time.perf_counter()
    first = b56.rollout(pilot, train, limit=512)
    rollout_seconds = time.perf_counter() - start
    # A synthetic physical-zero buffer suffices for timing the differentiable
    # path regardless of the randomly selected window start.
    predicted = torch.empty_like(train.target)
    predicted[:] = torch.tensor(pilot.scaled(b56.ZERO, b56.ZERO)[1], dtype=torch.float32)
    predicted[:, :first.shape[1]] = first
    multi = b56.optimization_epoch(pilot, member, optimizer, train, pool, indices, rng,
                                  context=b56.padded_context(pilot, predicted))
    factor = b56.WINDOWS / len(indices)
    warm_cost = warmup["optimizer_seconds"] * factor * b56.WARMUP_EPOCHS
    refresh_estimate = rollout_seconds * max(train.lengths) / first.shape[1]
    epoch_cost = multi["optimizer_seconds"] * factor + 1.4 * refresh_estimate / b56.REFRESH_EVERY
    epochs = int(np.clip(math.floor((TARGET_SECONDS - warm_cost) / epoch_cost), 12, 24))
    return epochs, {"timed_windows": len(indices), "timed_rollout_steps_per_case": first.shape[1],
                    "timed_rollout_cases": len(train.lengths), "warmup_seconds": warmup["optimizer_seconds"],
                    "multistep_seconds": multi["optimizer_seconds"], "rollout_seconds": rollout_seconds,
                    "estimated_multistep_epoch_seconds": epoch_cost, "target_seconds_per_member": TARGET_SECONDS,
                    "warmup_epochs": b56.WARMUP_EPOCHS, "multistep_epochs": epochs,
                    "epoch_policy": "clip(floor((target-warm_cost)/epoch_cost),12,24); CPU timings only",
                    "pilot_weights_discarded": True, "pilot_saw_development_labels": False}


def fit_members(model, train, development, dev_cases, pool, multi_epochs, out):
    samples = np.stack([np.random.default_rng(seed).integers(len(pool), size=b56.WINDOWS)
                        for seed in model.member_seeds])
    np.savez_compressed(out / "bootstrap.npz", pool_case_index=pool[:, 0], pool_start_step=pool[:, 1],
                        member_pool_indices=samples, seeds=model.member_seeds)
    summaries = []
    with (out / "training_log.csv").open("x", newline="") as stream:
        columns = ("seed", "epoch", "horizon_steps", "nll", "scored_steps", "last_gradient_norm",
                   "optimizer_seconds", "context_seconds", "dev_seconds", "dev_masked_rmse_N")
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for seed, member, selection in zip(model.member_seeds, model.members, samples, strict=True):
            start = time.perf_counter()
            optimizer = b56.optimizer_for(member)
            rng = np.random.default_rng(seed + 1000)
            context, best_weights = None, None
            best_score = np.inf
            for epoch in range(1, b56.WARMUP_EPOCHS + multi_epochs + 1):
                multi = epoch - b56.WARMUP_EPOCHS
                context_seconds = 0.0
                if multi > 0 and (multi - 1) % b56.REFRESH_EVERY == 0:
                    timer = time.perf_counter()
                    context = b56.padded_context(model, b56.rollout(model, train, members=(member,)))
                    context_seconds = time.perf_counter() - timer
                log = b56.optimization_epoch(model, member, optimizer, train, pool, selection, rng, context=context)
                log.update(seed=seed, epoch=epoch, horizon_steps=b56.HORIZON if multi > 0 else 1,
                           context_seconds=context_seconds, dev_seconds=0.0, dev_masked_rmse_N=None)
                if multi > 0 and (multi % b56.REFRESH_EVERY == 0 or multi == multi_epochs):
                    timer = time.perf_counter()
                    predicted = b56.rollout(model, development, members=(member,))
                    score = b56.masked_rmse(model, predicted, dev_cases)
                    log.update(dev_seconds=time.perf_counter() - timer, dev_masked_rmse_N=score)
                    if score < best_score:
                        best_score = score
                        best_epoch = epoch
                        best_weights = copy.deepcopy(member.state_dict())
                writer.writerow(log)
                stream.flush()
                print(f"seed={seed} epoch={epoch} horizon={log['horizon_steps']} "
                      f"NLL={log['nll']:.5f} dev_RMSE={log['dev_masked_rmse_N']} "
                      f"optimizer_s={log['optimizer_seconds']:.2f} context_s={context_seconds:.2f}", flush=True)
            member.load_state_dict(best_weights)
            summaries.append({"seed": seed, "epochs": b56.WARMUP_EPOCHS + multi_epochs,
                              "best_epoch": best_epoch, "best_member_dev_masked_rmse_N": best_score,
                              "parameter_count": sum(p.numel() for p in member.parameters()),
                              "wall_seconds": time.perf_counter() - start})
    return summaries


def write_prediction(out, times, reference, distribution, idx=0):
    out.mkdir(parents=True, exist_ok=False)
    n = len(times)
    delta = distribution["mean"][idx, :n]
    file = out / "predictions.csv"
    data.write_csv(file, ("physical_time", *data.DELTAS, *data.FORCES),
                   np.column_stack((times, delta, reference[:n] + delta)))
    spread = [np.sqrt(distribution[key][idx, :n]) for key in ("aleatoric_var", "epistemic_var", "total_var")]
    columns = tuple(f"conditional_{kind}_std_{name}_N" for kind in ("aleatoric", "epistemic", "total")
                    for name in data.FORCES)
    data.write_csv(out / "uncertainty.csv", ("physical_time", *columns), np.column_stack((times, *spread)))
    np.savez_compressed(out / "member_distributions.npz", physical_time=times,
                        member_mean_delta_N=distribution["member_means"][:, idx, :n],
                        member_conditional_var_N2=distribution["member_vars"][:, idx, :n],
                        member_seeds=b56.SEEDS)
    return file


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def comparison(out, dev, reference, distribution, baseline, freeze):
    """C-compatible force columns and equal-case, equal-region development metrics."""
    from flow_control.cli.taskb_ssnn import load_weights, predict

    meta = read_json(baseline / "preprocessing.json")
    previous = load_weights("ssnn", baseline / freeze["models"]["ssnn"], freeze["state_size"], b56.DT)
    scores, controls, calibration, receipts = [], [], [], []
    for i, case in enumerate(dev):
        n = len(case.mask)
        times = data.model_times(n, b56.DT)
        ref = reference[:n]
        path = write_prediction(out / "development_predictions" / case.case_id / "b56", times, ref, distribution, i)
        delta_ssnn = predict("ssnn", previous, meta, case.commands)
        ssnn_dir = out / "development_predictions" / case.case_id / "ssnn"
        ssnn_dir.mkdir()
        ssnn_path = ssnn_dir / "predictions.csv"
        data.write_csv(ssnn_path, ("physical_time", *data.DELTAS, *data.FORCES),
                       np.column_stack((times, delta_ssnn, ref + delta_ssnn)))
        schedule = out / "development_commands" / f"{case.case_id}.csv"
        schedule.parent.mkdir(exist_ok=True)
        data.write_csv(schedule, ("t_start", "t_end", *data.COMMANDS),
                       np.column_stack((times - b56.DT, times, case.commands)))
        receipts.append({"case_id": case.case_id, "family_id": case.family_id, "rows": n,
                         "scored_steps": int(case.mask.sum()), "command": str(schedule.relative_to(out)),
                         "command_sha256": data.sha256(schedule),
                         "predictions": {kind: {"path": str(p.relative_to(out)), "sha256": data.sha256(p)}
                                         for kind, p in (("b56", path), ("ssnn", ssnn_path))}})
        for name, delta in (("b56", distribution["mean"][i, :n]), ("ssnn", delta_ssnn),
                            ("zero_delta", np.zeros_like(case.delta))):
            error = delta - case.delta
            full = np.sqrt(np.mean(error**2, axis=0))
            masked = np.sqrt(np.mean(error[case.mask]**2, axis=0))
            for j, region in enumerate(data.FORCES):
                scores.append({"model": name, "case_id": case.case_id, "family_id": case.family_id,
                               "region": region[3:], "rows": n, "unique_rows": int(case.mask.sum()),
                               "rmse_N": float(full[j]), "unique_rmse_N": float(masked[j])})
            truth = ref + case.delta
            prediction = ref + delta
            arrays = [np.column_stack((x, x.sum(axis=1))) for x in (truth, prediction, ref)]
            for j, region in enumerate((*[r[3:] for r in data.FORCES], "six_report_sum")):
                row = {"model": name, "case_id": case.case_id, "region": region}
                for metric, fn in (("upward_mean", np.mean), ("demeaned_rms", np.std)):
                    a, p, r = [float(fn(x[:, j])) for x in arrays]
                    row.update({f"{metric}_truth_N": a, f"{metric}_prediction_N": p,
                                f"{metric}_all_off_N": r, f"{metric}_error_N": p - a,
                                f"{metric}_truth_change_N": a - r, f"{metric}_prediction_change_N": p - r})
                controls.append(row)
        std = np.sqrt(distribution["total_var"][i, :n])
        err = distribution["mean"][i, :n] - case.delta
        for j, region in enumerate(data.FORCES):
            idx = case.mask
            calibration.append({"case_id": case.case_id, "region": region[3:],
                                "masked_conditional_std_mean_N": float(std[idx, j].mean()),
                                "masked_conditional_normal_95_coverage":
                                    float((np.abs(err[idx, j]) <= 1.95996398454 * std[idx, j]).mean())})

    write_csv(out / "case_region_scores.csv", scores)
    write_csv(out / "case_control_scores.csv", controls)
    write_csv(out / "development_uncertainty.csv", calibration)
    ssnn.write_json(out / "development_prediction_index.json", receipts)
    summary = {}
    for name in ("b56", "ssnn", "zero_delta"):
        rows = [row for row in scores if row["model"] == name]
        total = [row for row in controls if row["model"] == name and row["region"] == "six_report_sum"]
        summary[name] = {"masked_rmse_N": float(np.mean([x["unique_rmse_N"] for x in rows])),
                         "full_rmse_N": float(np.mean([x["rmse_N"] for x in rows])),
                         "six_report_mean_mae_N": float(np.mean([abs(x["upward_mean_error_N"]) for x in total])),
                         "six_report_rms_mae_N": float(np.mean([abs(x["demeaned_rms_error_N"]) for x in total]))}
    original = read_json(baseline / "development_summary.json")["models"]["ssnn"]
    if (abs(summary["ssnn"]["masked_rmse_N"] - original["mean_case_region_rmse_n"]) > 0.005
            or abs(summary["ssnn"]["full_rmse_N"] - original["full_window_case_region_rmse_n"]) > 0.005):
        raise ValueError("SS-NN 比较重放与冻结开发分数不一致")
    return summary, float(np.mean([row["masked_conditional_normal_95_coverage"] for row in calibration]))


def train_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data-dir", "split-release", "ssnn-bundle", "output-dir"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    out = ssnn.reserve_output(args.output_dir, parser)
    started = time.perf_counter()
    root, release, baseline = (p.resolve() for p in (args.data_dir, args.split_release, args.ssnn_bundle))
    code = source_fingerprints()
    train, dev, reference, fingerprints, freeze, baseline_sha = verified_cohort(root, release, baseline)
    print(f"Verified {len(train)} train, {len(dev)} development; sealed trajectories closed", flush=True)
    flow = read_json(baseline / "preprocessing.json")
    train_flows = [b56.command_flow(case.commands, flow) for case in train]
    dev_flows = [b56.command_flow(case.commands, flow) for case in dev]
    scaler = b56.training_scaler(train, train_flows)
    model = b56.new_model(scaler)
    tr = b56.tracks(model, train_flows, train)
    de = b56.tracks(model, dev_flows)
    pool = b56.training_windows(tr)
    plan = {"members": b56.SEEDS, "hidden_sizes": b56.WIDTHS, "dt_s": b56.DT,
            "input_delays_native_steps": b56.INPUT_DELAYS, "output_delays_native_steps": b56.OUTPUT_DELAYS,
            "input_history_oldest_s": max(b56.INPUT_DELAYS) * b56.DT,
            "output_history_oldest_s": max(b56.OUTPUT_DELAYS) * b56.DT,
            "horizon_steps": b56.HORIZON, "loss_horizon_s": b56.HORIZON * b56.DT,
            "batch_size": b56.BATCH, "windows_per_epoch": b56.WINDOWS, "pool_windows": len(pool),
            "warmup_epochs": b56.WARMUP_EPOCHS, "context_refresh_epochs": b56.REFRESH_EVERY,
            "optimizer": {"learning_rate": b56.LEARNING_RATE, "weight_decay": b56.WEIGHT_DECAY,
                          "clip": b56.CLIP}, "cpu_threads": THREADS,
            "warmup": "one scored target with physical-zero output history",
            "multistep": "autonomous training prefix contexts for 20 native free steps; Gaussian NLL on scored rows",
            "bootstrap": "fixed per-seed sampling with replacement from non-overlapping scored training blocks",
            "selection": "lowest member masked development native full-rollout RMSE, earliest tied checkpoint",
            "ensemble": "all five selected members, common ensemble-mean feedback, conditional uncertainty",
            "development_used_for_checkpoint_selection": True, **ssnn.FLAGS}
    ssnn.write_json(out / "training_plan.json", plan)
    multi_epochs, timings = pilot_budget(scaler, tr, pool)
    ssnn.write_json(out / "timing_pilot.json", timings)
    print("CPU timing pilot:", json.dumps(timings), flush=True)
    members = fit_members(model, tr, de, dev, pool, multi_epochs, out)
    ssnn.write_json(out / "member_summary.json", members)
    model.provenance = {"source": "Task B provisional validation.sim", "rollout": plan,
                        "split_manifest_sha256": SPLIT_SHA, "ssnn_freeze_sha256": baseline_sha,
                        "member_selection": members}
    model.save(out / "ensemble")
    shutil.copyfile(baseline / "off_reference.csv", out / "off_reference.csv")
    shutil.copyfile(baseline / "preprocessing.json", out / "command_flow.json")
    # Evaluate the weights through the same loader as independent inference.
    reloaded = ProbabilisticEnsembleROM.load(out / "ensemble")
    timer = time.perf_counter()
    rolled = b56.physical_distribution(reloaded, b56.rollout(reloaded, de, keep_spread=True))
    elapsed = time.perf_counter() - timer
    summary, coverage = comparison(out, dev, reference, rolled, baseline, freeze)
    ssnn.write_json(out / "development_summary.json", {
        "status": "PROVISIONAL_TRAIN_DEV", "fit_cases": len(train), "development_cases": len(dev),
        "development_used_for_checkpoint_selection": True, "models": summary,
        "b56_masked_conditional_normal_95_coverage": coverage,
        "uncertainty": "one-step conditional moment-matched Gaussian around ensemble mean-feedback rollout",
        "cpu_batch_rollout_seconds": elapsed, "wall_seconds": time.perf_counter() - started,
        **ssnn.FLAGS,
    })
    if source_fingerprints() != code:
        raise ValueError("训练期间运行源码变动，不能冻结")
    inputs = ("ensemble/model_metadata.json", "ensemble/manifest.json", "ensemble/weights.pt",
              "off_reference.csv", "command_flow.json")
    products = [p for p in out.rglob("*") if p.is_file() and p.name != "run_console.log"]
    ssnn.write_json(out / "freeze_manifest.json", {
        "schema": SCHEMA, "status": "PROVISIONAL_TRAIN_DEV",
        "dataset": fingerprints, "code": code, "baseline_ssnn_freeze_sha256": baseline_sha,
        "runtime_files": inputs, "files": {str(p.relative_to(out)): data.sha256(p) for p in sorted(products)},
        "contract": {"start_s": data.START, "dt_s": b56.DT, "solver_dt_s": b56.DT,
                     "sampling": "right_endpoint", "command_columns": data.COMMANDS, "delta_columns": data.DELTAS,
                     "absolute_columns": data.FORCES, "input_delay_steps": b56.INPUT_DELAYS,
                     "output_delay_steps": b56.OUTPUT_DELAYS, "prehistory": "physical zeros"},
        **ssnn.FLAGS,
    })
    print("Completed development comparison:", json.dumps(summary), flush=True)
    return 0


def predict_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("model-dir", "schedule", "output-dir"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(THREADS)
    timer = time.perf_counter()
    root = args.model_dir.resolve()
    freeze_path = root / "freeze_manifest.json"
    frozen = read_json(freeze_path)
    if (frozen["schema"] != SCHEMA or tuple(frozen["contract"]["input_delay_steps"]) != b56.INPUT_DELAYS
            or tuple(frozen["contract"]["output_delay_steps"]) != b56.OUTPUT_DELAYS):
        raise ValueError("B56 冻结时序合同不匹配")
    for name in ("ensemble/model_metadata.json", "ensemble/manifest.json", "ensemble/weights.pt",
                 "off_reference.csv", "command_flow.json"):
        if data.sha256(root / name) != frozen["files"][name]:
            raise ValueError(f"B56 冻结文件指纹不符 {name}")
    model = ProbabilisticEnsembleROM.load(root / "ensemble")
    u = data.read_commands(args.schedule, b56.DT)
    reference = data.read_reference(root / "off_reference.csv", b56.DT)
    if len(u) > len(reference):
        raise ValueError("全关参考覆盖不足")
    mapped = b56.command_flow(u, read_json(root / "command_flow.json"))
    stream = b56.tracks(model, [mapped])
    result = b56.physical_distribution(model, b56.rollout(model, stream, keep_spread=True))
    path = write_prediction(args.output_dir, data.model_times(len(u), b56.DT), reference, result)
    ssnn.write_json(args.output_dir / "prediction_manifest.json", {
        "model": "b56", "source_freeze_sha256": data.sha256(freeze_path), "rows": len(u),
        "command_sha256": data.sha256(args.schedule), "output_sha256": data.sha256(path),
        "uncertainty_sha256": data.sha256(args.output_dir / "uncertainty.csv"),
        "cpu_elapsed_ms": (time.perf_counter() - timer) * 1000, **ssnn.FLAGS,
    })
    return 0

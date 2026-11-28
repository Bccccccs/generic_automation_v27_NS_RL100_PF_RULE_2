"""Run the paired Task B v2 SS-NN study and replay its frozen candidates."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from flow_control.cli import taskb_ssnn as cli
from flow_control.cli.taskb_b56 import verified_cohort
from flow_control.rom import taskb_ssnn as models, taskb_ssnn_data as data
from flow_control.rom.taskb_ssnn_damped import CommandSegments, DampedMemorySSNN
from flow_control.rom.taskb_ssnn_memory import response_states

SCHEMA = "taskB_ssnn_v2_freeze_v1"
PRE_REGISTERED_SHA = "0dc865981162e9f571e6b8a6ac89c20f62488619657d71176b819aab92932c7e"
DT = data.SOLVER_DT
PHASES = ("actuation", "early_recovery", "late_recovery")


def read_json(path):
    return json.loads(path.read_text())


def code_hashes():
    code = cli.source_fingerprints()
    for relative in ("flow_control/cli/taskb_ssnn_v2.py", "flow_control/rom/taskb_ssnn_damped.py",
                     "flow_control/rom/taskb_ssnn_memory.py", "flow_control/cli/taskb_b56.py"):
        code[relative] = data.sha256(cli.ROOT / relative)
    return code


def phase_ids(commands):
    active = np.flatnonzero(np.any(commands != 0, axis=1))
    off = int(active[-1]) + 1 if len(active) else 0
    return np.searchsorted([off, off + round(0.1 / DT)], np.arange(len(commands)), side="right")


@torch.no_grad()
def cache(cases, baseline, flow, reference):
    entries = []
    for c in cases:
        u = models.predict_flow(c.commands, np.asarray(flow["flow_retention"]),
                                np.asarray(flow["flow_gain"])) / flow["input_scale_kg_s"]
        base, _ = baseline.base.rollout(torch.as_tensor(u[None], dtype=torch.float32))
        entries.append({"case": c, "segments": CommandSegments.from_commands(u), "base": base[0],
                        "fixed": torch.from_numpy(response_states(u, DT)),
                        "target": torch.as_tensor(c.delta, dtype=torch.float32),
                        "reference": torch.as_tensor(reference[:len(u)], dtype=torch.float32),
                        "phase": torch.from_numpy(phase_ids(c.commands)),
                        "valid": np.flatnonzero(c.mask)})
    return entries


def init_model(baseline, learned):
    model = DampedMemorySSNN(baseline.base.size, DT / data.DT, baseline.readout.in_features)
    missing, unexpected = model.load_state_dict(baseline.state_dict(), strict=False)
    if set(missing) != {"tau_adjustment", "frequency_adjustment"} or unexpected:
        raise ValueError("冻结 SS-NN 主干或读出结构不匹配")
    model.base.requires_grad_(False)
    model.tau_adjustment.requires_grad_(learned)
    model.frequency_adjustment.requires_grad_(learned)
    return model


def optimizer(model, cfg, learned):
    groups = [{"params": [*model.hidden.parameters(), *model.readout.parameters()], "lr": cfg["head_lr"]}]
    if learned:
        groups.append({"params": [model.tau_adjustment, model.frequency_adjustment], "lr": cfg["pole_lr"]})
    return torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])


def batch_loss(prediction, actual, ref, phase, scales, normalizers, segmented):
    diff = prediction - actual
    wave = (diff / scales).square().mean(1).mean(1)
    summed_pred, summed_actual = (prediction + ref).sum(dim=2), (actual + ref).sum(dim=2)
    mean = ((summed_pred - summed_actual).mean(1) / normalizers[1]).square()
    rms = ((summed_pred.std(dim=1, unbiased=False) - summed_actual.std(dim=1, unbiased=False))
           / normalizers[2]).square()
    if not segmented:
        return (0.7 * wave + 0.1 * mean + 0.2 * rms).mean()
    phases = torch.arange(len(PHASES))
    mask = (phase[:, None, :] == phases[None, :, None]).float()
    count = mask.sum(2)
    weights = mask / count.clamp(min=1)[:, :, None]
    active = (count > 0).sum(1).clamp(min=1)
    phase_wave = (weights * (diff / scales).square().mean(2)[:, None]).sum((1, 2)) / active

    def rms_by_region(signal):
        average = weights @ signal
        centered = signal[:, None, :, :] - average[:, :, None, :]
        power = (weights[:, :, :, None] * centered.square()).sum(2)
        return (power + 1e-8).sqrt()

    magnitude = (rms_by_region(prediction + ref) - rms_by_region(actual + ref)) / scales
    phase_rms = (magnitude.square().mean(2) * (count > 0)).sum(1) / active
    return (0.4 * wave + 0.1 * mean + 0.2 * rms + 0.15 * phase_wave + 0.15 * phase_rms).mean()


def epoch(model, opt, train, cfg, rng, scales, norms, *, learned, segmented):
    losses = []
    for group in np.array_split(rng.permutation(len(train)), cfg["case_batches_per_epoch"]):
        selected = []
        rates = model.rates() if learned else None
        for i in group:
            x = train[i]
            total = cfg["stratified_scored_steps_per_case"]
            idx = x["valid"][((np.arange(total) + rng.random(total)) * len(x["valid"]) / total).astype(int)]
            feature = model.features(x["segments"], idx, rates=rates) if learned else x["fixed"][idx]
            selected.append((feature, x["base"][idx], x["target"][idx], x["reference"][idx], x["phase"][idx]))
        features, base, target, ref, phase = (torch.stack(a) for a in zip(*selected, strict=True))
        prediction = (base + model.correction(features)) * scales
        loss = batch_loss(prediction, target, ref, phase, scales, norms, segmented)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"], error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
    return float(np.mean(losses))


@torch.no_grad()
def predict_cached(model, items, scales, learned):
    rates = model.rates() if learned else None
    predictions = []
    for x in items:
        features = model.features(x["segments"], rates=rates) if learned else x["fixed"]
        predictions.append(((x["base"] + model.correction(features)) * scales).numpy().astype(float))
    return predictions


def metrics(predictions, dev, reference):
    rows = []
    for prediction, case in zip(predictions, dev, strict=True):
        ref = reference[:len(prediction)]
        err = prediction - case.delta
        p_total = (ref + prediction).sum(axis=1)
        q_total = (ref + case.delta).sum(axis=1)
        off = ref.sum(axis=1)
        rows.append({
            "case_id": case.case_id, "family_id": case.family_id, "scored_steps": int(case.mask.sum()),
            "full_steps": len(err), "masked_regional_rmse_N": np.sqrt(np.mean(err[case.mask]**2, 0)).tolist(),
            "full_regional_rmse_N": np.sqrt(np.mean(err**2, 0)).tolist(),
            "mean_truth_change_N": float((q_total - off).mean()),
            "mean_prediction_change_N": float((p_total - off).mean()),
            "rms_truth_change_N": float(q_total.std() - off.std()),
            "rms_prediction_change_N": float(p_total.std() - off.std()),
        })
    summary = {
        "masked_rmse_N": float(np.mean([r["masked_regional_rmse_N"] for r in rows])),
        "full_rmse_N": float(np.mean([r["full_regional_rmse_N"] for r in rows])),
        "total_mean_mae_N": float(np.mean([abs(r["mean_prediction_change_N"] - r["mean_truth_change_N"]) for r in rows])),
        "total_rms_mae_N": float(np.mean([abs(r["rms_prediction_change_N"] - r["rms_truth_change_N"]) for r in rows])),
    }
    return summary, rows


def score(summary, norms):
    return float(np.array([summary["masked_rmse_N"], summary["total_mean_mae_N"],
                           summary["total_rms_mae_N"]]) / norms @ [0.7, 0.1, 0.2])


def fit_arm(out, baseline, train, cached_dev, dev, reference, plan, epochs, arm, seed, scales, norms, logs):
    started = time.perf_counter()
    learned, segmented = arm.startswith("learned"), arm.endswith("segmented")
    rng = np.random.default_rng(seed)
    cfg = plan["optimizer"]
    model = init_model(baseline, learned)
    opt = optimizer(model, cfg, learned)
    best_score = np.inf
    identifier = f"{arm}_seed{seed}"
    for number in range(1, epochs + 1):
        loss = epoch(model, opt, train, cfg, rng, scales, norms, learned=learned, segmented=segmented)
        log = {"candidate": identifier, "epoch": number, "train_loss": loss, "dev_score": None}
        if number % plan["evaluate_every_epochs"] == 0:
            predictions = predict_cached(model, cached_dev, scales, learned)
            summary, _ = metrics(predictions, dev, reference)
            current = score(summary, norms.numpy())
            log.update(dev_score=current, **summary)
            if current < best_score:
                best_score, best_epoch = current, number
                best = copy.deepcopy(model.state_dict())
        logs.write(json.dumps(log, allow_nan=False) + "\n")
        logs.flush()
    model.load_state_dict(best)
    weights = identifier + ".pt"
    torch.save(best, out / weights)
    tau, hz = model.pole_values()
    entry = {"weights": weights, "learned": learned, "arm": arm, "seed": seed, "best_epoch": best_epoch,
             "epochs": epochs, "updates": epochs * cfg["case_batches_per_epoch"], "selection_score": best_score,
             "total_parameters": sum(p.numel() for p in model.parameters()),
             "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
             "tau_s": tau.detach().tolist(), "oscillation_hz": hz.detach().tolist(),
             "cpu_seconds": time.perf_counter() - started}
    print(json.dumps({"candidate": identifier, **entry}), flush=True)
    return entry, predict_cached(model, cached_dev, scales, learned)


def phase_results(name, predictions, dev, reference):
    rows = []
    for pred, case in zip(predictions, dev, strict=True):
        phase = phase_ids(case.commands)
        for j, label in enumerate(PHASES):
            for mode, mask in (("masked", case.mask), ("full", np.ones(len(phase), dtype=bool))):
                keep = (phase == j) & mask
                if not keep.any():
                    continue
                ref = reference[:len(phase)][keep]
                error = pred[keep] - case.delta[keep]
                amplitude_error = np.abs((ref + pred[keep]).std(0) - (ref + case.delta[keep]).std(0))
                for region, rmse, amplitude in zip(data.FORCES, np.sqrt(np.mean(error**2, axis=0)),
                                                     amplitude_error, strict=True):
                    rows.append({"candidate": name, "case_id": case.case_id, "phase": label, "scope": mode,
                                 "region": region, "rows": int(keep.sum()), "rmse_N": rmse,
                                 "absolute_demeaned_rms_abs_error_N": amplitude})
    return rows


def publish_development(out, candidates, predictions, dev, reference):
    index = {}
    (out / "development_commands").mkdir()
    for i, case in enumerate(dev):
        times = data.model_times(len(case.commands), DT)
        command = out / "development_commands" / (case.case_id + ".csv")
        data.write_csv(command, ("t_start", "t_end", *data.COMMANDS),
                       np.column_stack((times - DT, times, case.commands)))
        result = {}
        for name in candidates:
            dest = out / "development_predictions" / case.case_id / name
            dest.mkdir(parents=True)
            file = dest / "predictions.csv"
            delta = predictions[name][i]
            data.write_csv(file, ("physical_time", *data.DELTAS, *data.FORCES),
                           np.column_stack((times, delta, reference[:len(times)] + delta)))
            result[name] = {"path": str(file.relative_to(out)), "sha256": data.sha256(file)}
        index[case.case_id] = {"family_id": case.family_id, "rows": len(times),
                              "scored_steps": int(case.mask.sum()), "command": str(command.relative_to(out)),
                              "command_sha256": data.sha256(command), "predictions": result}
    return index


def train_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "split-release", "baseline", "study-plan", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    a = parser.parse_args(argv)
    if data.sha256(a.study_plan) != PRE_REGISTERED_SHA:
        parser.error("预登记规则文件指纹不符")
    plan = read_json(a.study_plan)
    out = cli.reserve_output(a.output_dir, parser)
    started = time.perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    code = code_hashes()
    root, release, base = (p.resolve() for p in (a.data_dir, a.split_release, a.baseline))
    train, dev, ref, dataset, old, old_hash = verified_cohort(root, release, base)
    if old_hash != plan["base_freeze_sha256"] or dataset["split_manifest"]["sha256"] != plan["split_manifest_sha256"]:
        raise ValueError("冻结基线或划分与预登记不一致")
    baseline_weights = old["models"]["ssnn"]
    baseline = cli.load_weights("ssnn", base / baseline_weights, old["state_size"], DT)
    flow = read_json(base / "preprocessing.json")
    norms = torch.tensor(read_json(base / "development_summary.json")["normalizers_n"], dtype=torch.float32)
    scales = torch.tensor(flow["output_scale_n"], dtype=torch.float32)
    cache_train, cache_dev = [cache(cases, baseline, flow, ref) for cases in (train, dev)]
    shutil.copyfile(a.study_plan, out / "study_plan.json")
    for name in ("off_reference.csv", "preprocessing.json", baseline_weights):
        shutil.copyfile(base / name, out / name)

    cfg = plan["optimizer"]
    pilot = init_model(baseline, learned=True)
    pilot_optimizer = optimizer(pilot, cfg, learned=True)
    rng = np.random.default_rng(plan["paired_seeds"][0])
    timer = time.perf_counter()
    for _ in range(2):
        epoch(pilot, pilot_optimizer, cache_train, cfg, rng, scales, norms, learned=True, segmented=True)
    per_epoch = (time.perf_counter() - timer) / 2
    budget = int(np.clip(int(25 / per_epoch / 5) * 5, plan["min_epochs"], plan["max_epochs"]))
    timing = {"pilot_epochs": 2, "pilot_seconds_per_epoch": per_epoch, "common_epochs": budget,
              "cpu_threads": 1, "pilot_development_seen": False, "pilot_weights_discarded": True}
    cli.write_json(out / "timing_pilot.json", timing)
    print(json.dumps({"train": len(train), "development": len(dev), **timing}), flush=True)

    predictions = {"frozen_width96": [cli.predict("ssnn", baseline, flow, c.commands) for c in dev]}
    original_metrics, _ = metrics(predictions["frozen_width96"], dev, ref)
    parent_summary = read_json(base / "development_summary.json")["models"]["ssnn"]
    np.testing.assert_allclose([original_metrics["masked_rmse_N"], original_metrics["full_rmse_N"]],
                               [parent_summary["mean_case_region_rmse_n"], parent_summary["full_window_case_region_rmse_n"]],
                               rtol=0, atol=0.005)
    candidates = {"frozen_width96": {"weights": baseline_weights, "arm": "frozen_width96",
                                     "selection_score": score(original_metrics, norms.numpy())}}
    with (out / "training_history.jsonl").open("x") as logs:
        for arm in plan["arms"]:
            for seed in plan["paired_seeds"]:
                key = f"{arm}_seed{seed}"
                candidates[key], predictions[key] = fit_arm(
                    out, baseline, cache_train, cache_dev, dev, ref, plan, budget, arm, seed, scales, norms, logs)
    family_scores = {arm: float(np.mean([x["selection_score"] for x in candidates.values() if x["arm"] == arm]))
                     for arm in ("frozen_width96", *plan["arms"])}
    winner = min(family_scores, key=family_scores.get)
    champion = min((k for k in candidates if candidates[k]["arm"] == winner),
                   key=lambda k: (candidates[k]["selection_score"], candidates[k].get("seed", 0)))

    predictions["zero_delta"] = [np.zeros_like(c.delta) for c in dev]
    development = {}
    phase_rows = []
    for name, prediction in predictions.items():
        summary, rows = metrics(prediction, dev, ref)
        development[name] = {"summary": summary, "cases": rows}
        phase_rows += phase_results(name, prediction, dev, ref)
    with (out / "case_phase_region.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(phase_rows[0]))
        writer.writeheader()
        writer.writerows(phase_rows)
    cli.write_json(out / "development_metrics.json", development)
    index = publish_development(out, (*candidates, "zero_delta"), predictions, dev, ref)
    cli.write_json(out / "development_prediction_index.json", index)
    cli.write_json(out / "selection.json", {"arms_mean_score": family_scores, "champion": champion,
                                           "candidates": candidates, "fit_normalizers": norms.tolist(),
                                           "development_used_for_selection": True, "wall_seconds": time.perf_counter() - started})
    if code_hashes() != code:
        raise ValueError("训练期间相关源码发生变化")
    files = {str(p.relative_to(out)): data.sha256(p) for p in sorted(out.rglob("*")) if p.is_file()}
    cli.write_json(out / "freeze_manifest.json", {
        "schema": SCHEMA, "status": "PROVISIONAL_TRAIN_DEV", "dataset": dataset, "code": code,
        "baseline_ssnn_freeze_sha256": old_hash, "models": {"ssnn": candidates[champion]["weights"]},
        "champion": champion, "candidates": candidates, "files": files, "state_size": old["state_size"],
        "contract": {"start_s": data.START, "dt_s": DT, "solver_dt_s": DT, "sampling": "right_endpoint",
                     "command_columns": data.COMMANDS, "delta_columns": data.DELTAS, "absolute_columns": data.FORCES},
        **cli.FLAGS,
    })
    print(json.dumps({"champion": champion, "arms_mean_score": family_scores}), flush=True)
    return 0


def predict_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model-dir", "schedule", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--candidate")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    root = args.model_dir.resolve()
    frozen_path = root / "freeze_manifest.json"
    freeze = read_json(frozen_path)
    if freeze["schema"] != SCHEMA or freeze["contract"]["dt_s"] != DT:
        raise ValueError("模型冻结合同不匹配")
    candidate = args.candidate or freeze["champion"]
    if candidate not in freeze["candidates"]:
        parser.error(f"未知候选 {candidate}")
    weights = freeze["candidates"][candidate]["weights"]
    for name in (weights, "preprocessing.json", "off_reference.csv"):
        if Path(name).name != name or data.sha256(root / name) != freeze["files"][name]:
            raise ValueError(f"冻结文件指纹不符 {name}")
    if candidate == "frozen_width96":
        model = cli.load_weights("ssnn", root / weights, freeze["state_size"], DT)
    else:
        state = torch.load(root / weights, map_location="cpu", weights_only=True)
        model = DampedMemorySSNN(freeze["state_size"], DT / data.DT, state["readout.weight"].shape[1])
        model.load_state_dict(state)
        model.eval()
    commands = data.read_commands(args.schedule, DT)
    reference = data.read_reference(root / "off_reference.csv", DT)
    if len(commands) > len(reference):
        raise ValueError("全关参考覆盖不足")
    delta = cli.predict("ssnn", model, read_json(root / "preprocessing.json"), commands)
    out = cli.reserve_output(args.output_dir, parser)
    path = out / "predictions.csv"
    data.write_csv(path, ("physical_time", *data.DELTAS, *data.FORCES),
                   np.column_stack((data.model_times(len(delta), DT), delta, reference[:len(delta)] + delta)))
    cli.write_json(out / "prediction_manifest.json", {
        "model": candidate, "source_freeze_sha256": data.sha256(frozen_path), "rows": len(delta),
        "command_sha256": data.sha256(args.schedule), "output_sha256": data.sha256(path), **cli.FLAGS,
    })
    return 0

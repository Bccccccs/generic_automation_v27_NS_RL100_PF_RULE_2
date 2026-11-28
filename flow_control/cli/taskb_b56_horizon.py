"""Paired native B56 horizon ablation with matched training exposure."""

from __future__ import annotations

import argparse
import copy
import csv
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from flow_control.cli import taskb_ssnn as cli, taskb_b56 as prior
from flow_control.rom import taskb_b56 as b56, taskb_ssnn_data as data
from flow_control.rom.probabilistic_rom import ProbabilisticEnsembleROM

HORIZONS = (20, 100, 500)
MACRO = 500
BLOCKS_PER_UPDATE = 2
UPDATES_PER_EPOCH = 16
THREADS = 2
REFRESH = 4
TARGET_SECONDS = 40


def code_hashes():
    code = prior.source_fingerprints()
    relative = "flow_control/cli/taskb_b56_horizon.py"
    code[relative] = data.sha256(cli.ROOT / relative)
    return code


def batch_loss(model, member, train, context, blocks, horizon):
    # Every update visits the same native scored rows, regardless of horizon.
    cases, starts = torch.as_tensor(blocks).unbind(1)
    subdivisions = torch.arange(0, MACRO, horizon)
    cases = cases.repeat_interleave(len(subdivisions))
    starts = (starts[:, None] + subdivisions).flatten()
    ticks = starts[:, None] + torch.arange(horizon)
    targets, valid = train.target[cases[:, None], ticks], train.mask[cases[:, None], ticks]
    commands = b56.input_features(train.inputs, cases, ticks)
    pad = b56.OUTPUT_DELAYS[0]
    prefix = context[cases[:, None], starts[:, None] + torch.arange(pad)]
    past = list(prefix.unbind(1))
    n_inputs = len(b56.INPUT_DELAYS) * 6
    first, tail = member[0], member[1:]
    parts = F.linear(commands, first.weight[:, :n_inputs], first.bias).unbind(1)
    outputs = []
    for k, part in enumerate(parts):
        history = torch.cat([past[pad + k - lag] for lag in b56.OUTPUT_DELAYS], dim=1)
        raw = tail(part + F.linear(history, first.weight[:, n_inputs:]))
        outputs.append(raw)
        past.append(raw[:, :6])
    mean, logvar = model._distribution_heads(torch.stack(outputs, dim=1), None)
    nll = 0.5 * (logvar[valid] + (targets[valid] - mean[valid]).square() * (-logvar[valid]).exp()).mean()
    if not torch.isfinite(nll):
        raise ValueError("B56 时域对照训练损失非有限")
    return nll, int(valid.sum())


def update(model, member, opt, train, context, blocks, horizon):
    opt.zero_grad(set_to_none=True)
    loss, scored = batch_loss(model, member, train, context, blocks, horizon)
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(member.parameters(), b56.CLIP, error_if_nonfinite=True)
    opt.step()
    return float(loss.detach()), scored, float(grad)


def warmup(model, member, train, pool, seed):
    selection = np.random.default_rng(seed).integers(len(pool), size=b56.WINDOWS)
    rng = np.random.default_rng(seed + 1000)
    opt = b56.optimizer_for(member)
    history = [b56.optimization_epoch(model, member, opt, train, pool, selection, rng)
               for _ in range(b56.WARMUP_EPOCHS)]
    return copy.deepcopy(member.state_dict()), copy.deepcopy(opt.state_dict()), history


def timed_budget(scaler, train, blocks):
    model = b56.new_model(scaler, seeds=(b56.SEEDS[0],))
    member = model.members[0]
    started = time.perf_counter()
    pred = b56.rollout(model, train, limit=512)
    refresh_seconds = (time.perf_counter() - started) * max(train.lengths) / pred.shape[1]
    seed = torch.tensor(model.scaled(b56.ZERO, b56.ZERO)[1], dtype=torch.float32)
    zero = seed.expand(len(train.lengths), train.target.shape[1], 6)
    context = b56.padded_context(model, zero)
    times = {}
    for horizon in HORIZONS:
        opt = b56.optimizer_for(member)
        started = time.perf_counter()
        for i in range(3):
            update(model, member, opt, train, context, blocks[i * 2:i * 2 + 2], horizon)
        times[str(horizon)] = (time.perf_counter() - started) / 3
    estimated = {h: UPDATES_PER_EPOCH * t + 1.4 * refresh_seconds / REFRESH for h, t in times.items()}
    epochs = int(np.clip(math.floor(TARGET_SECONDS / max(estimated.values())), 6, 12))
    return {"cpu_threads": THREADS, "timed_updates_per_horizon": 3, "seconds_per_update": times,
            "estimated_context_seconds": refresh_seconds, "est_epoch_seconds": estimated,
            "common_multistep_epochs": epochs, "pilot_saw_dev": False, "pilot_weights_discarded": True}


def train_member(model, member, start, train, de, dev, block_pool, seed, horizon, epochs, writer, stream):
    t0 = time.perf_counter()
    weights, optimizer_state, warm = start
    member.load_state_dict(weights)
    opt = b56.optimizer_for(member)
    opt.load_state_dict(copy.deepcopy(optimizer_state))
    rng = np.random.default_rng(seed + 2000)
    sampled = np.random.default_rng(seed).integers(len(block_pool), size=BLOCKS_PER_UPDATE * UPDATES_PER_EPOCH)
    best = None
    best_value = np.inf
    total_scored = 0
    for n in range(1, epochs + 1):
        context_seconds = 0.0
        if (n - 1) % REFRESH == 0:
            clock = time.perf_counter()
            context = b56.padded_context(model, b56.rollout(model, train, members=(member,)))
            context_seconds = time.perf_counter() - clock
        blocks = block_pool[rng.permutation(sampled)]
        elapsed = time.perf_counter()
        logs = [update(model, member, opt, train, context, blocks[i:i + BLOCKS_PER_UPDATE], horizon)
                for i in range(0, len(blocks), BLOCKS_PER_UPDATE)]
        optimizer_seconds = time.perf_counter() - elapsed
        seen = sum(x[1] for x in logs)
        total_scored += seen
        nll = sum(x[0] * x[1] for x in logs) / seen
        candidate_score = None
        if n % REFRESH == 0 or n == epochs:
            candidate_score = b56.masked_rmse(model, b56.rollout(model, de, members=(member,)), dev)
            if candidate_score < best_value:
                best_value = candidate_score
                best_epoch = n
                best = copy.deepcopy(member.state_dict())
        writer.writerow((seed, horizon, n, len(logs), seen, nll, optimizer_seconds, context_seconds, candidate_score))
        stream.flush()
    result = {"seed": seed, "horizon_steps": horizon, "gradient_horizon_ms": horizon * b56.DT * 1000,
              "scored_exposure": total_scored, "warmup_epochs": len(warm),
              "warmup_updates": len(warm) * (b56.WINDOWS // b56.BATCH), "warmup": warm,
              "multistep_epochs": epochs, "multistep_updates": epochs * UPDATES_PER_EPOCH,
              "best_multistep_epoch": best_epoch, "best_member_masked_rmse_N": best_value,
              "parameter_count": sum(p.numel() for p in member.parameters()), "wall_seconds": time.perf_counter() - t0}
    print(json_summary(result), flush=True)
    return best, result


def json_summary(result):
    import json

    return json.dumps({k: v for k, v in result.items() if k != "warmup"})


def freeze_ensemble(out, model, weights, member_info, ds, plan, training_path,
                    baseline, parent, parent_sha, dev, de, reference, source_code, selection):
    out.mkdir()
    for member, candidate in zip(model.members, weights, strict=True):
        member.load_state_dict(candidate)
    contract = {"start_s": data.START, "dt_s": b56.DT, "solver_dt_s": b56.DT, "sampling": "right_endpoint",
                "prehistory": "physical zeros", "command_columns": data.COMMANDS, "delta_columns": data.DELTAS,
                "absolute_columns": data.FORCES, "input_delay_steps": b56.INPUT_DELAYS, "output_delay_steps": b56.OUTPUT_DELAYS}
    model.provenance = {"ablation": plan, "members": member_info, "baseline_ssnn_freeze_sha256": parent_sha}
    model.save(out / "ensemble")
    for source, target in (("off_reference.csv", "off_reference.csv"), ("preprocessing.json", "command_flow.json")):
        shutil.copyfile(baseline / source, out / target)
    model = ProbabilisticEnsembleROM.load(out / "ensemble")
    started = time.perf_counter()
    rolled = b56.physical_distribution(model, b56.rollout(model, de, keep_spread=True))
    elapsed = time.perf_counter() - started
    score, coverage = prior.comparison(out, dev, reference, rolled, baseline, parent)
    cli.write_json(out / "development_summary.json", {"models": score, "masked_conditional_normal_95_coverage": coverage,
                                                       "batch_rollout_seconds": elapsed, "development_used_for_selection": True,
                                                       **cli.FLAGS})
    cli.write_json(out / "member_summary.json", member_info)
    files = {str(p.relative_to(out)): data.sha256(p) for p in sorted(out.rglob("*")) if p.is_file()}
    if code_hashes() != source_code:
        raise ValueError("B56 对照运行期间源码改变")
    cli.write_json(out / "freeze_manifest.json", {"schema": prior.SCHEMA, "status": "PROVISIONAL_TRAIN_DEV",
                  "dataset": ds, "code": source_code, "baseline_ssnn_freeze_sha256": parent_sha,
                  "runtime_files": ("ensemble/model_metadata.json", "ensemble/manifest.json", "ensemble/weights.pt",
                                    "off_reference.csv", "command_flow.json"), "files": files, "contract": contract,
                  "study_plan_sha256": data.sha256(training_path), "horizon_selection": selection, **cli.FLAGS})
    return score


def main(argv=None):
    if argv is not None and "--stage" in argv:
        from flow_control.cli.taskb_b56_stage import main as staged

        return staged(argv)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "split-release", "baseline", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    out = cli.reserve_output(args.output_dir, parser)
    code = code_hashes()
    baseline = args.baseline.resolve()
    train, dev, reference, ds, parent, parent_sha = prior.verified_cohort(
        args.data_dir.resolve(), args.split_release.resolve(), baseline)
    flow = prior.read_json(baseline / "preprocessing.json")
    train_flow = [b56.command_flow(c.commands, flow) for c in train]
    dev_flow = [b56.command_flow(c.commands, flow) for c in dev]
    scaler = b56.training_scaler(train, train_flow)
    model = b56.new_model(scaler)
    tracks = b56.tracks(model, train_flow, train)
    de = b56.tracks(model, dev_flow)
    if any(n % MACRO for n in tracks.lengths):
        raise ValueError("对照要求训练轨迹能分为完整的 500 步块")
    block_pool = np.array([(i, start) for i, n in enumerate(tracks.lengths)
                           for start in range(0, n, MACRO) if tracks.mask[i, start:start + MACRO].any()])
    choice = np.random.default_rng(193).choice(len(block_pool), 6, replace=False)
    plan = {"horizon_steps": HORIZONS, "dt_s": b56.DT, "cpu_threads": THREADS, "widths": b56.WIDTHS,
            "seeds": b56.SEEDS, "updates_per_epoch": UPDATES_PER_EPOCH, "physical_block_steps": MACRO,
            "blocks_per_update": BLOCKS_PER_UPDATE,
            "budget": "From training-only pilot, floor(40 s / slowest estimated epoch), clipped 6..12 epochs.",
            "selection": "Screen all three at seed 42, choose lowest checkpointed masked development RMSE among 100 and 500. "
                         "Complete selected new horizon and matched 20-step comparator for seeds 43–46; include screened seed 42.",
            "compared_exposure": "Same 500-step bootstrap blocks, masks, 16 updates/epoch and warmup for each paired seed. "
                                "Each 500-step block is subdivided into true free-rollout gradient windows; contexts at each "
                                "subwindow start come from the autonomous training prefixes refreshed every four epochs.",
            "early_stop": "none; checkpoints every four multistep epochs and at final epoch. Earliest tied checkpoint.",
            "all_off": "Same as frozen SS-NN, absolute force restoration only",
            "cohort": {"fit": 50, "development": 10, "sealed_payloads_opened": 0}, **cli.FLAGS}
    path = out / "study_plan.json"
    cli.write_json(path, plan)
    timing = timed_budget(scaler, tracks, block_pool[choice])
    cli.write_json(out / "timing_pilot.json", timing)
    print(json_summary(timing), flush=True)
    epochs = timing["common_multistep_epochs"]
    pool = b56.training_windows(tracks)
    states, summaries = {}, {}
    began = time.perf_counter()
    with (out / "training_log.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("seed", "horizon_steps", "multistep_epoch", "updates", "scored_steps", "nll",
                         "optimizer_seconds", "context_seconds", "dev_masked_rmse_N"))
        initial = warmup(model, model.members[0], tracks, pool, b56.SEEDS[0])
        screen = {}
        for horizon in HORIZONS:
            states[horizon, 42], summaries[horizon, 42] = train_member(
                model, model.members[0], initial, tracks, de, dev, block_pool, 42, horizon, epochs, writer, stream)
            torch.save(states[horizon, 42], out / f"screen_h{horizon}_seed42.pt")
            screen[str(horizon)] = summaries[horizon, 42]
        winner = min(HORIZONS[1:], key=lambda h: summaries[h, 42]["best_member_masked_rmse_N"])
        selected = {"screen": screen, "selected_long_horizon_steps": winner, "matched_horizons_steps": [20, winner]}
        cli.write_json(out / "horizon_selection.json", selected)
        for seed, member in zip(b56.SEEDS[1:], model.members[1:], strict=True):
            initial = warmup(model, member, tracks, pool, seed)
            for horizon in (20, winner):
                states[horizon, seed], summaries[horizon, seed] = train_member(
                    model, member, initial, tracks, de, dev, block_pool, seed, horizon, epochs, writer, stream)
    results = {}
    for h in (20, winner):
        info = [summaries[h, seed] for seed in b56.SEEDS]
        results[str(h)] = freeze_ensemble(out / f"h{h}", model, [states[h, seed] for seed in b56.SEEDS], info,
                                          ds, plan, path, baseline, parent, parent_sha, dev, de, reference, code, selected)
    cli.write_json(out / "horizon_comparison.json", {"status": "PROVISIONAL_TRAIN_DEV", "matched_ensembles": results,
                                                   "wall_seconds": time.perf_counter() - began, **cli.FLAGS})
    print(json_summary(results), flush=True)
    return 0

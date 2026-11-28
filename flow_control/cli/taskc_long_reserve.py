"""用相同背景和种子配对训练两种长回合气量约束。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import socket
import time
import traceback

import numpy as np

from flow_control.cli import taskc_long_feedback as prior
from flow_control.cli.taskb_deep24 import checked
from flow_control.cli.taskb_spatial24 import FLAGS, ROOT, save, table
from flow_control.cli.taskc_deep24 import FIT_ROWS, read_reference
from flow_control.rom.taskb_ssnn_data import sha256
from flow_control.taskc import long_background, long_rl

PREVIOUS = ROOT / "artifacts/taskC_long_feedback_20261127_trial01"
GROUPS = {"free": None, "reserve": (50, 40)}
SPLITS = {"train": (30101, 512), "selection": (30102, 128), "final": (30203, 256)}
TOTAL_UNITS = long_rl.budget_units(prior.SLOTS)


def constraints(prefix_limit, *, uncapped=False):
    slots, units = prefix_limit if prefix_limit is not None else (0, None)
    return dict(prefix_limit=prefix_limit, prefix_slots=slots, prefix_max_units=units,
                prefix_max_mass_kg=round(units * long_rl.MASS_UNIT, 8) if units is not None else None,
                total_budget_units=None if uncapped else TOTAL_UNITS, total_budget_kg=None if uncapped else 5.72,
                max_same_port_level_slots=2, off_action_id=0)


def read_prior_inputs(previous):
    original = json.loads((previous / "experiment.json").read_text())
    quick = json.loads((previous / "quick_result.json").read_text())
    old_lock = json.loads(checked(previous / "policy_lock.json", quick["sha256"]["policy_lock.json"]).read_text())
    if original["slots"] != prior.SLOTS or original["seeds"] != list(prior.SEEDS):
        raise ValueError("既有回合长度或训练种子不符")
    if original["updates"] != prior.UPDATES or original["batch_size"] != prior.BATCH:
        raise ValueError("既有训练量与本轮配对配置不符")
    assets = {}
    for name in ("experiment.json", "slate.json", "kernel_audit.json", "background_train_audit.json",
                 "background_selection_audit.json"):
        path = checked(previous / name, old_lock["sha256"][name])
        assets[name] = dict(path=str(path), sha256=old_lock["sha256"][name])
    kernel_audit = json.loads((previous / "kernel_audit.json").read_text())
    assets["response_bank.npz"] = dict(path=str(checked(previous / "response_bank.npz", kernel_audit["archive_sha256"])),
                                      sha256=kernel_audit["archive_sha256"])
    for split in ("train", "selection"):
        audit = json.loads((previous / f"background_{split}_audit.json").read_text())
        if audit["seed"] != SPLITS[split][0] or audit["generated"]["count"] != SPLITS[split][1]:
            raise ValueError("既有背景的种子或数量与本轮注册不符")
        name = f"background_{split}.npy"
        path = checked(previous / name, audit["sha256"])
        assets[name] = dict(path=str(path), sha256=audit["sha256"])
    model = Path(original["model"])
    checked(model / "model_lock.json", original["model_lock_sha256"])
    for name, digest in original["model_weights_sha256"].items():
        checked(model / name, digest)
    source = checked(Path(original["background"]["reference"]), original["background"]["reference_sha256"])
    trace = read_reference(source, FIT_ROWS)
    prior.read_slate(previous / "slate.json")
    return original, assets, trace


def register(out, previous):
    original, assets, trace = read_prior_inputs(previous)
    source_paths = [Path(__file__), Path(long_rl.__file__), Path(prior.__file__), Path(long_background.__file__),
                    ROOT / "scripts/workflow.py"]
    save(out / "experiment.json", dict(
        registered_utc=prior.stamp(), host=socket.gethostname(), previous_trial=str(previous),
        previous_policy_lock_sha256=sha256(previous / "policy_lock.json"), assets=assets,
        model=original["model"], model_lock_sha256=original["model_lock_sha256"], models=prior.MODELS, train_model=prior.TRAIN_MODEL,
        background_reference=dict(path=original["background"]["reference"], sha256=original["background"]["reference_sha256"],
                                  fitted_rows=FIT_ROWS, interval_s_open_closed=original["background"]["interval_s_open_closed"]),
        background_splits=SPLITS, seeds=prior.SEEDS, updates=prior.UPDATES, batch_size=prior.BATCH,
        groups={key: constraints(value) for key, value in GROUPS.items()}, devices=prior.DEVICES,
        slot_s=.1, slots=prior.SLOTS, recovery_s=.3, startup_history_s=.1, score_duration_s=10.3,
        native_dt_s=.0001, quick_dt_s=prior.BIN_DT, mass_unit_kg=long_rl.MASS_UNIT,
        learning_rate=long_rl.LEARNING_RATE, exploration=long_rl.EXPLORATION, gae_lambda=long_rl.LAMBDA,
        paired_training="Both are feedback policies initialized from scratch. For each seed both receive identical initial weights, ordered background indices and uniform action draws.",
        selection="Per group maximize local mean gain on the same 128 selection backgrounds; report attention64 for comparison. Ties go to the first seed.",
        reward="Paired all-off minus controlled population standard deviation of the sum of the six lift channels over 10.3 seconds including recovery, in N.",
        assessment="Seven-slot adjacent-action training approximation; separate native closed-loop evaluation.",
        source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in source_paths},
        cfd_steps=0, sealed_read=False, **FLAGS))
    shutil.copyfile(previous / "slate.json", out / "slate.json")
    return trace


def load_kernels(previous):
    with np.load(previous / "response_bank.npz", allow_pickle=False) as f:
        return ({m: f[f"kernels_{m}"] for m in prior.MODELS},
                {m: f[f"initial_{m}"] for m in prior.MODELS})


def usage(result, actions, prefix_limit):
    units = long_rl.units(actions)[result["sequences"]]
    before = units[:, :50].sum(1)
    after = units[:, 50:].sum(1)
    if prefix_limit is not None and (units[:, :prefix_limit[0]].sum(1) > prefix_limit[1]).any():
        raise ValueError("前50槽气量超过上限")
    return before * long_rl.MASS_UNIT, after * long_rl.MASS_UNIT


def fit_group(out, previous, group, prefix_limit, device, center, scale, *, gae_lambda=long_rl.LAMBDA,
              seeds=prior.SEEDS, uncapped=False, progress_file=None):
    model = json.loads((out / "experiment.json").read_text())["train_model"]
    actions, action_groups = prior.read_slate(out / "slate.json")
    train = np.load(previous / "background_train.npy", mmap_mode="r")
    select = np.load(previous / "background_selection.npy", mmap_mode="r")
    kernels, initial = load_kernels(previous)
    entries, training = [], []
    for seed in seeds:
        def progress(row):
            prior.publish(out / (progress_file or f"state_{group}.json"),
                          dict(group=group, seed=seed, device=device, updated_utc=prior.stamp(), **row))
            prior.log(out, f"{group} GPU{device} seed={seed} update={row['update']}/{prior.UPDATES} gain_N={row['mean_sample_gain_N']:.3f}")
        weights, curve = long_rl.train(seed, train, kernels[model], initial[model], actions, action_groups,
                                       center, scale, device=device, updates=prior.UPDATES,
                                       batch_size=prior.BATCH, feedback=True, progress=progress,
                                       prefix_limit=prefix_limit, gae_lambda=gae_lambda, uncapped=uncapped)
        if curve[-1]["decisions"] != prior.UPDATES * prior.BATCH * prior.SLOTS or not all(
                np.isfinite(value).all() for value in weights.values()):
            raise ValueError("训练未完成计划决策量或权重包含非有限值")
        file = out / f"{group}_s{seed}.npz"
        np.savez(file, **weights)
        with np.load(file, allow_pickle=False) as stored:
            weights = dict(stored)
        scores, first_half, gas = {}, {}, {}
        for m in prior.MODELS:
            r = long_rl.rollout(weights, select, kernels[m], initial[m], actions, action_groups,
                                device=device, mode="feedback", prefix_limit=prefix_limit, uncapped=uncapped)
            prior.audit_rollout(r, select, actions, uncapped=uncapped)
            before, _ = usage(r, actions, prefix_limit)
            scores[m] = float(r["gain_N"].mean())
            first_half[m] = float(before.mean())
            if uncapped:
                gas[m] = dict(mean_blowing_kg=float(r["blowing_mass_kg"].mean()),
                              mean_suction_kg=float(r["suction_mass_kg"].mean()),
                              mean_combined_kg=float(r["mass_kg"].mean()),
                              episodes_above_prior_5_72kg=int((r["mass_kg"] > 5.72+1e-9).sum()))
        entry = dict(group=group, seed=seed, device=device, file=file.name, sha256=sha256(file), feedback=True,
                     selection_mean_N=scores, selection_N=scores[model], selection_first_half_kg=first_half,
                     gae_lambda=gae_lambda,
                     training_background_index_sha256=curve[-1]["background_sha256"],
                     **constraints(prefix_limit, uncapped=uncapped))
        if uncapped:
            entry.update(uncapped=True, selection_gas=gas)
        save(out / f"selection_{group}_s{seed}.json", entry)
        rows = [dict(group=group, seed=seed, device=device, **r) for r in curve]
        table(out / f"training_{group}_s{seed}.csv", rows)
        entries.append(entry)
        training.extend(rows)
        prior.log(out, f"{group} seed={seed} selection mean gains {scores}")
    return entries, training


def fit_pairs(out, previous, trace, groups):
    prior.state(out, "TRAINING", progress_files=[f"state_{g}.json" for g in groups])
    center, scale = trace.mean(0), np.maximum(trace.std(0), 1.)
    with ProcessPoolExecutor(len(prior.DEVICES), mp_context=mp.get_context("spawn")) as pool:
        jobs = [pool.submit(fit_group, out, previous, group, device=device, center=center, scale=scale, **settings)
                for (group, settings), device in zip(groups.items(), prior.DEVICES)]
        results = [job.result() for job in jobs]
    entries = [e for batch, _ in results for e in batch]
    rows = [row for _, curve in results for row in curve]
    for seed in prior.SEEDS:
        histories = [tuple(r["background_sha256"] for r in rows if r["seed"] == seed and r["group"] == g)
                     for g in groups]
        if len(set(histories)) != 1:
            raise ValueError("配对训练背景索引不一致")
    table(out / "training.csv", rows)
    selected = {g: max((e for e in entries if e["group"] == g), key=lambda e: e["selection_N"]) for g in groups}
    return selected, entries


def freeze(out, previous, trace):
    selected, entries = fit_pairs(out, previous, trace, {g: dict(prefix_limit=cap) for g, cap in GROUPS.items()})
    experiment = json.loads((out / "experiment.json").read_text())
    slate_sha256 = sha256(out / "slate.json")
    lock = dict(schema_version=1, created_utc=prior.stamp(), selected=selected, candidates=entries,
                groups={g: constraints(cap) for g, cap in GROUPS.items()}, slots=prior.SLOTS, slot_s=.1, recovery_slots=3,
                total_budget_units=TOTAL_UNITS, mass_unit_kg=long_rl.MASS_UNIT,
                slate_file="slate.json", slate_sha256=slate_sha256, model=experiment["model"],
                model_lock_sha256=experiment["model_lock_sha256"], models=experiment["models"],
                experiment_file="experiment.json", experiment_sha256=sha256(out / "experiment.json"),
                training_sha256=sha256(out / "training.csv"),
                native_decision="long_rl.decision(..., feedback=True, prefix_limit=selected[group].prefix_limit), remaining_units tracks whole-episode budget",
                cfd_steps=0, sealed_read=False, **FLAGS)
    prior.publish(out / "reserve_policy_lock.json", lock)
    prior.state(out, "POLICIES_FROZEN", seeds={g: e["seed"] for g, e in selected.items()})
    return lock


def score(out, previous, trace, lock):
    seed, count = SPLITS["final"]
    background = long_background.backgrounds(trace, seed, count, prior.SLOTS, dt=prior.BIN_DT)
    file = out / "background_final.npy"
    np.save(file, background, allow_pickle=False)
    save(out / "background_final_audit.json", dict(seed=seed, sha256=sha256(file),
                                                  **long_background.background_audit(trace, background)))
    actions, action_groups = prior.read_slate(out / "slate.json")
    kernels, initial = load_kernels(previous)
    results, summary, episodes, comparisons = {}, [], [], []
    for device, model in zip(prior.DEVICES, prior.MODELS):
        for group, entry in lock["selected"].items():
            cap = entry["prefix_limit"]
            with np.load(checked(out / entry["file"], entry["sha256"]), allow_pickle=False) as stored:
                weights = dict(stored)
            r = long_rl.rollout(weights, background, kernels[model], initial[model], actions, action_groups,
                                device=device, mode="feedback", prefix_limit=cap)
            prior.audit_rollout(r, background, actions)
            before, after = usage(r, actions, cap)
            results[group] = r
            gain = r["gain_N"]
            summary.append(dict(model=model, group=group, seed=entry["seed"], episodes=count,
                                mean_gain_N=float(gain.mean()), mean_gain_pct=float((100 * gain / r["rms_off_N"]).mean()),
                                improved=int((gain > 0).sum()), mean_first_half_kg=float(before.mean()),
                                max_first_half_kg=float(before.max()), mean_second_half_kg=float(after.mean()),
                                mean_total_kg=float(r["mass_kg"].mean())))
            for i, seq in enumerate(r["sequences"]):
                episodes.append(dict(model=model, group=group, episode=i, gain_N=gain[i], rms_off_N=r["rms_off_N"][i],
                                     rms_on_N=r["rms_on_N"][i], first_half_kg=before[i], second_half_kg=after[i],
                                     total_kg=r["mass_kg"][i], actions=" ".join(map(str, seq))))
        np.testing.assert_array_equal(results["free"]["rms_off_N"], results["reserve"]["rms_off_N"])
        difference = results["reserve"]["gain_N"] - results["free"]["gain_N"]
        comparisons.append(dict(model=model, episodes=count, reserve_minus_free_mean_N=float(difference.mean()),
                                reserve_better=int((difference > 0).sum())))
    table(out / "summary.csv", summary)
    table(out / "paired_comparisons.csv", comparisons)
    table(out / "rollouts.csv", episodes)
    files = ("reserve_policy_lock.json", "summary.csv", "paired_comparisons.csv", "rollouts.csv", "background_final_audit.json")
    prior.publish(out / "quick_result.json", dict(completed_utc=prior.stamp(), assessment="finite-kernel training approximation",
                  seed=seed, summary=summary, paired_comparisons=comparisons,
                  sha256={f: sha256(out / f) for f in files}, cfd_steps=0, sealed_read=False, **FLAGS))


def run(out, previous):
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    try:
        trace = register(out, previous.resolve())
        lock = freeze(out, previous, trace)
        prior.state(out, "QUICK_EVALUATION")
        score(out, previous, trace, lock)
        prior.state(out, "QUICK_EVALUATION_COMPLETE", seconds=round(time.monotonic() - started, 1))
    except KeyboardInterrupt:
        prior.state(out, "STOPPED", reason="SIGINT")
        raise
    except Exception as exc:
        prior.state(out, "FAILED", exception=repr(exc), traceback=traceback.format_exc())
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--previous", type=Path, default=PREVIOUS)
    args = parser.parse_args(argv)
    run(args.out, args.previous)
    return 0

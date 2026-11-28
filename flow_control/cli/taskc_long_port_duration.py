"""Sweep local-ROM spray/suction durations, then train and verify long feedback policies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import groupby
import json
import multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from flow_control.cli import taskc_long_feedback as prior
from flow_control.cli import taskc_long_uncapped_eval as old_eval
from flow_control.cli.taskb_deep24 import checked
from flow_control.cli.taskb_spatial24 import FLAGS, ROOT, save, table
from flow_control.cli.taskc_deep24 import FIT_ROWS, read_reference
from flow_control.cli.taskc_long_native_eval import score
from flow_control.rom import taskb_spatial_refine as local
from flow_control.rom.taskb_ssnn_data import sha256
from flow_control.taskc import long_background, long_native, long_rl
from flow_control.taskc import port_duration_bank as bank, port_duration_rl as rl

MODEL = ROOT / "artifacts/taskB_spatial24_local_seed29_20261127_trial01"
OLD_POLICY = ROOT / "artifacts/taskC_long_uncapped_20261127_trial01"
SPLITS = {"train": (281101, 512), "selection": (281102, 128), "final": (281103, 64)}
MILESTONES = (500, 1000, 2000)
EXTENSION = (3000, 4000)
PROFILES = "profiles.npz"
NATIVE_STATE = {}


def read(path):
    return json.loads(path.read_text())


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def sources():
    files = (Path(__file__), Path(bank.__file__), Path(rl.__file__), Path(local.__file__),
             Path(long_rl.__file__), Path(long_native.__file__), Path(long_background.__file__),
             ROOT / "flow_control/taskc/variable_flow_bank.py",
             ROOT / "flow_control/rom/taskb_spatial24.py",
             ROOT / "flow_control/rom/taskb_ssnn_memory.py")
    return {str(path.relative_to(ROOT)): sha256(path) for path in files}


def prepare(out, workers):
    model_file = MODEL / "model.pt"
    model_lock = read(MODEL / "model_lock.json")
    checked(model_file, model_lock["model_sha256"])
    ref = checked(MODEL / "off_reference.csv", model_lock["off_sha256"])
    old_lock = read(OLD_POLICY / "uncapped_policy_lock.json")
    old = old_lock["selected"]["uncapped"]
    old_slate = checked(OLD_POLICY / "slate.json", old_lock["slate_sha256"])
    old_weights = checked(OLD_POLICY / old["file"], old["sha256"])
    contract = dict(model="local", parameters=334, model_file=str(model_file), model_sha256=sha256(model_file),
                    reference=str(ref), reference_sha256=sha256(ref),
                    old_slate=str(old_slate), old_slate_sha256=sha256(old_slate),
                    old_weights=str(old_weights), old_weights_sha256=sha256(old_weights),
                    sources=sources(), slots=prior.SLOTS, slot_s=.1, recovery_s=.3,
                    duration_ms=[100 * n for n in bank.DURATIONS],
                    scan_start_slots=list(bank.STARTS), scan_background_count=64,
                    action_groups=["off","single","same","mixed"], max_simultaneous=2,
                    maximum_absolute_flow_kg_s=1.43, total_mass_limit_kg=None,
                    active_candidates=1200, active_candidate_durations=7200,
                    screening="1 ms mean of frozen local native isolated pulse, eight post-release slots",
                    training_selection="1 ms local fast response; common fixed selection bank at every milestone",
                    seeds=list(prior.SEEDS), batch=prior.BATCH, checkpoints=list(MILESTONES),
                    extension=dict(checkpoints=list(EXTENSION), median_gain_increase_N=20., minimum_improving_seeds=2),
                    splits=SPLITS, workers=workers, cfd_steps=0, sealed_read=False, **FLAGS)
    save(out / "experiment.json", contract)
    prior.state(out, "GENERATING_BACKGROUNDS")
    trace = read_reference(ref, FIT_ROWS)
    generated = {}
    for split in ("train", "selection"):
        seed, count = SPLITS[split]
        generated[split] = long_background.backgrounds(trace, seed, count, prior.SLOTS)
        np.save(out / f"background_{split}.npy", generated[split], allow_pickle=False)
    prior.state(out, "SCREENING")
    commands, labels, groups, scores = bank.screen(
        model_file, generated["train"][:64], workers,
        lambda done,n: prior.state(out, "SCREENING", completed=done, total=n))
    old_commands = read(old_slate)["commands"]
    chosen = bank.shortlist(commands, groups, scores, old_commands)
    shortlisted = set(chosen.tolist())
    rows = []
    for i in range(1, len(commands)):
        for j, width in enumerate(bank.DURATIONS):
            r = scores[i,j]
            rows.append(dict(id=i, command=labels[i], group=groups[i], duration_ms=width*100,
                             mean_gain_N=float(r.mean()), gain_p85_N=float(np.quantile(r,.85)),
                             fraction_improved=float((r > 0.).mean()), retained=i in shortlisted))
    table(out / "pulse_screen.csv", rows)
    np.save(out / "pulse_screen_gain_N.npy", scores, allow_pickle=False)
    catalogue = dict(global_ids=chosen.tolist(), commands=commands[chosen].tolist(),
                     groups=[groups[i] for i in chosen], labels=[labels[i] for i in chosen])
    save(out / "catalogue.json", catalogue)
    prior.state(out, "BUILDING_LOCAL_PROFILES", retained_actions=len(chosen)-1)
    profiles = bank.response_bank(model_file, commands[chosen], workers,
                                  lambda done,n: prior.state(out, "BUILDING_LOCAL_PROFILES", completed=done, total=n))
    np.savez(out / PROFILES, **profiles)
    if sha256(model_file) != contract["model_sha256"] or sources() != contract["sources"]:
        raise ValueError("准备阶段的冻结模型或训练源文件发生变化")
    files = ("experiment.json", "background_train.npy", "background_selection.npy", "pulse_screen.csv",
             "pulse_screen_gain_N.npy", "catalogue.json", PROFILES)
    save(out / "prepare_receipt.json", {name: sha256(out / name) for name in files})
    prior.state(out, "LOCAL_PROFILES_READY", screened=len(rows), shortlist=len(chosen)-1)


def read_prepared(out):
    fingerprints = read(out / "prepare_receipt.json")
    for name, digest in fingerprints.items():
        checked(out / name, digest)
    contract = read(out / "experiment.json")
    for name in ("model", "reference", "old_slate", "old_weights"):
        path = contract["model_file" if name == "model" else name]
        checked(Path(path), contract[f"{name}_sha256"])
    if sources() != contract["sources"]:
        raise ValueError("试验的训练源文件与准备阶段不符")
    return contract


def _fit_device(out, device, seeds, checkpoints, restore):
    contract = read(out / "experiment.json")
    slate = read(out / "catalogue.json")
    commands = np.asarray(slate["commands"])
    trace = read_reference(Path(contract["reference"]), FIT_ROWS)
    bg = {s: np.load(out / f"background_{s}.npy", mmap_mode="r") for s in ("train","selection")}
    profiles = load(out / PROFILES)
    completed = []
    for seed in seeds:
        def progress(update, gain, mass, coverage):
            prior.publish(out / f"state_s{seed}.json", dict(seed=seed, device=device, update=update,
                          target=max(checkpoints), gain_N=gain, mass_kg=mass, unique_pairs=coverage))
            prior.log(out, f"local cuda:{device} seed={seed} {update}/{max(checkpoints)} gain={gain:.1f} N coverage={coverage}")

        def checkpoint(update, weights, gain, mass, snapshot):
            stem = f"s{seed}_u{update}"
            weight = out / f"{stem}.npz"
            np.savez(weight, **weights)
            np.savez(out / f"{stem}_checkpoint.npz", **snapshot)
            row = dict(seed=seed, device=device, update=update, selection_gain_N=gain, mass_kg=mass,
                       file=weight.name, sha256=sha256(weight), checkpoint=f"{stem}_checkpoint.npz",
                       checkpoint_sha256=sha256(out / f"{stem}_checkpoint.npz"))
            save(out / f"{stem}.json", row)
            completed.append(row)
            prior.log(out, f"local seed={seed} fixed selection at {update}: {gain:.1f} N")

        snapshot = None
        if restore:
            receipt = read(out / f"s{seed}_u{restore}.json")
            snapshot = load(checked(out / receipt["checkpoint"], receipt["checkpoint_sha256"]))
        rl.train(seed, slate["groups"], trace.mean(0), np.maximum(trace.std(0),1.), bg["train"], bg["selection"],
                 commands, profiles, device, checkpoints, prior.BATCH, checkpoint, progress, snapshot)
    return completed


def _train_stage(out, checkpoints, restore=None):
    with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn")) as pool:
        jobs = [pool.submit(_fit_device, out, device, prior.SEEDS[device::2], checkpoints, restore)
                for device in prior.DEVICES]
        return [row for job in jobs for row in job.result()]


def train(out):
    contract = read_prepared(out)
    prior.state(out, "TRAINING", checkpoints=MILESTONES)
    rows = _train_stage(out, MILESTONES)
    fixed = {(r["seed"], r["update"]): r["selection_gain_N"] for r in rows}
    changes = [fixed[s,2000] - fixed[s,1000] for s in prior.SEEDS]
    extend = bool(np.median(changes) > contract["extension"]["median_gain_increase_N"] and
                  sum(d > 0 for d in changes) >= contract["extension"]["minimum_improving_seeds"])
    save(out / "extension_decision.json", dict(gain_change_N=changes, extend=extend))
    if extend:
        prior.state(out, "EXTENDING_TRAINING", checkpoints=EXTENSION)
        rows.extend(_train_stage(out, EXTENSION, restore=MILESTONES[-1]))
    rows.sort(key=lambda r: (r["seed"], r["update"]))
    selected = max(rows, key=lambda r: r["selection_gain_N"])
    table(out / "checkpoint_selection.csv", rows)
    slate = read(out / "catalogue.json")
    coverage = np.zeros((len(slate["commands"]), max(bank.DURATIONS)+1), dtype=np.int64)
    for seed in prior.SEEDS:
        row = max((r for r in rows if r["seed"] == seed), key=lambda r:r["update"])
        coverage += load(checked(out / row["checkpoint"], row["checkpoint_sha256"]))["coverage"].reshape(coverage.shape)
    table(out / "training_coverage.csv", [
        dict(id=idx, command=label, duration_ms=100*width, sampled=int(coverage[idx,width]))
        for idx, label in enumerate(slate["labels"]) for width in bank.DURATIONS])
    save(out / "policy_lock.json", dict(selected=selected, cfd_steps=0, sealed_read=False,
                                       checkpoint_selection_sha256=sha256(out / "checkpoint_selection.csv"),
                                       coverage_sha256=sha256(out / "training_coverage.csv"), **FLAGS))
    prior.state(out, "POLICY_FROZEN", seed=selected["seed"], update=selected["update"],
                unique_active_command_durations=int(np.count_nonzero(coverage[1:])), extended=extend)


def _evaluation_init(model, final, commands, weights, old_actions, old_weights):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    NATIVE_STATE.update(engine=long_native.NativeRollout(model, "cpu", "local"),
                        final=np.load(final, mmap_mode="r"), commands=commands, weights=weights,
                        old=SimpleNamespace(actions=old_actions, costs=long_rl.units(old_actions)), old_weights=old_weights)


def _evaluate_episode(episode):
    context = NATIVE_STATE
    engine = context["engine"]
    bg = np.repeat(context["final"][episode], 10, axis=0).astype(np.float64)
    slot = long_native.SLOT
    q = np.zeros((prior.SLOTS + rl.TAIL, 24))
    response = np.empty((len(q) * slot, 6))
    engine.reset()
    observed = bg[:slot]
    action, left = 0, 0
    segments = []
    for step in range(len(q)):
        if step < prior.SLOTS:
            if left == 0:
                history = observed.reshape(rl.TICKS, 10, 6).mean(1)
                action, left = rl.decision(context["weights"], history, context["commands"], action, step, prior.SLOTS)
                segments.append((step, left, action))
            q[step] = context["commands"][action]
            left -= 1
        wave = engine.step(q[step])
        response[step*slot:(step+1)*slot] = wave
        observed = bg[(step+1)*slot:(step+2)*slot] + wave
    old_ids, old_delta = old_eval.drive(engine, bg, context["old"],
                                       {"uncapped": context["old_weights"]}, "uncapped")
    off = bg[slot:].sum(1)
    cases = []
    for name, command, delta in (("feedback", q, response), ("old_two_slot", context["old"].actions[old_ids], old_delta)):
        cases.append(dict(episode=episode, policy=name, **score(off, delta.sum(1)),
                          blowing_kg=.1*float(np.maximum(command,0).sum()),
                          suction_kg=.1*float(np.maximum(-command,0).sum())))
    return cases, segments


def _sequence_segments(ids):
    start = 0
    for action, span in groupby(ids):
        width = sum(1 for _ in span)
        yield start, width, int(action)
        start += width


def fixed_sequences(out, weights, commands):
    selection = np.load(out / "background_selection.npy", mmap_mode="r")
    xp, context = rl._backend(0)
    with context:
        env = rl.Environment(xp, selection, commands, load(out / PROFILES))
        result = env.episode({k: xp.asarray(v) for k,v in weights.items()}, xp.arange(len(selection)))
        ids, gains = (rl._host(xp,result[k]) for k in ("actions", "gain"))
    selected = {}
    for i in np.argsort(-gains, kind="stable"):
        selected.setdefault(tuple(ids[i]), float(gains[i]))
        if len(selected) == 8:
            break
    return selected


def evaluate(out, workers):
    contract = read_prepared(out)
    locked = read(out / "policy_lock.json")["selected"]
    weights = load(checked(out / locked["file"], locked["sha256"]))
    stage = out / "native"
    stage.mkdir()
    prior.state(out, "EVALUATING_NATIVE")
    slate = read(out / "catalogue.json")
    commands = np.asarray(slate["commands"])
    candidates = fixed_sequences(out, weights, commands)
    model = Path(contract["model_file"])
    old_actions = np.asarray(read(Path(contract["old_slate"]))["commands"])
    trace = read_reference(Path(contract["reference"]), FIT_ROWS)
    final = long_background.backgrounds(trace, *SPLITS["final"], prior.SLOTS)
    final_file = stage / "backgrounds.npy"
    np.save(final_file, final, allow_pickle=False)
    old_weights = load(Path(contract["old_weights"]))
    gains, segments = [], []
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_evaluation_init,
                             initargs=(model, final_file, commands, weights, old_actions, old_weights)) as pool:
        for i, (scores, schedule) in enumerate(pool.map(_evaluate_episode, range(len(final)))):
            gains.extend(scores)
            segments.extend(dict(episode=i, start_ms=100*s, duration_ms=100*d, command=slate["labels"][a])
                            for s,d,a in schedule)
            if (i+1) % 8 == 0:
                prior.state(out, "EVALUATING_NATIVE", completed=i+1, total=len(final))
    table(stage / "rollouts.csv", gains)
    table(stage / "feedback_schedules.csv", segments)
    anchors = local.LocalMemoryROM.load(model)
    off = np.repeat(final[:,rl.TICKS:].sum(2, dtype=np.float64), 10, axis=1)
    off_rms = off.std(1)
    fixed_rows, fixed_schedules = [], []
    for index, (ids, proxy_score) in enumerate(candidates.items(), 1):
        cmd = np.concatenate((commands[list(ids)], np.zeros((rl.TAIL, 24))))
        delta = anchors.predict(np.repeat(cmd, long_native.SLOT, axis=0))[0].sum(1)
        gain = off_rms - (off + delta).std(1)
        fixed_rows.append(dict(candidate=index, source_selection_gain_N=proxy_score,
                               mean_gain_N=float(gain.mean()), median_gain_N=float(np.median(gain)),
                               wins=int((gain>0).sum()), total=len(gain), mass_kg=.1*float(abs(cmd).sum())))
        fixed_schedules.extend(dict(candidate=index, start_ms=100*s, duration_ms=100*d, command=slate["labels"][a])
                               for s,d,a in _sequence_segments(ids))
    table(stage / "fixed_scores.csv", fixed_rows)
    table(stage / "fixed_schedules.csv", fixed_schedules)
    gain = np.array([r["gain_N"] for r in gains]).reshape(-1,2)
    difference = gain[:,0] - gain[:,1]
    rng = np.random.default_rng(281104)
    draw = rng.integers(len(gain), size=(10000,len(gain)))
    read_prepared(out)
    checked(out / locked["file"], locked["sha256"])
    data = dict(status="COMPLETED_NATIVE_LOCAL", completion_utc=prior.stamp(),
                trajectories=len(gain), feedback_mean_gain_N=float(gain[:,0].mean()),
                old_two_slot_mean_gain_N=float(gain[:,1].mean()), paired_difference_N=float(difference.mean()),
                paired_95_interval_N=np.quantile(difference[draw].mean(1), [.025,.975]).tolist(),
                feedback_wins=int((difference>0).sum()), cfd_steps=0, sealed_read=False, **FLAGS,
                sha256={p.name:sha256(p) for p in stage.iterdir() if p.is_file()})
    prior.publish(stage / "result.json", data)
    prior.state(out, "COMPLETED_NATIVE_LOCAL", episodes=len(gain))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--stage", choices=("all","prepare","train","evaluate"), default="all")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("至少需要一个工作进程")
    out = args.out.resolve()
    if args.stage in ("all", "prepare"):
        out.mkdir(parents=True, exist_ok=False)
    elif not out.is_dir():
        parser.error("产物目录不存在")
    torch.set_num_threads(1)
    try:
        if args.stage in ("all", "prepare"):
            prepare(out, args.workers)
        if args.stage in ("all", "train"):
            if (out / "policy_lock.json").exists():
                raise ValueError("策略已冻结")
            train(out)
        if args.stage in ("all", "evaluate"):
            evaluate(out, args.workers)
    except KeyboardInterrupt:
        prior.state(out, "STOPPED", reason="SIGINT")
        raise
    except Exception as exc:
        prior.state(out, "FAILED", error=repr(exc))
        raise
    return 0

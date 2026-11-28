"""在冻结的双模型相邻动作近似上训练并评估 100 槽策略。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import socket
import time
import traceback

import numpy as np
import torch

from flow_control.cli.taskb_deep24 import checked, load_bundle
from flow_control.cli.taskb_spatial24 import FLAGS, ROOT, save, table
from flow_control.cli.taskc_deep24 import FIT_ROWS, START, read_reference
from flow_control.rom import taskb_deep24 as deep
from flow_control.rom.taskb_ssnn_data import SOLVER_DT, sha256
from flow_control.taskc import combo24_bank, combo24_gpu, long_background, long_bank, long_rl

COMBO = ROOT / "artifacts/taskC_combo24_gpu_20261127_trial01"
MODEL = ROOT / "artifacts/taskB_deep24_20261127_trial01/full"
MODELS = ("attention64", "local")
TRAIN_MODEL = "local"
MODES = ("feedback", "clock")
DEVICES = (0, 1)
SEEDS = (17, 29, 43)
SPLITS = {"train": (30101, 512), "selection": (30102, 128), "final": (30103, 256)}
RANDOM_SEED = 30104
SLOTS, UPDATES, BATCH = 100, 240, 64
BIN_DT = .001


def stamp():
    return datetime.now(timezone.utc).isoformat()


def publish(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def log(out, message):
    line = f"{stamp()} {message}"
    print(line, flush=True)
    with (out / "run_console.log").open("a") as stream:
        stream.write(line + "\n")


def state(out, stage, **detail):
    publish(out / "state.json", dict(stage=stage, updated_utc=stamp(), pid=os.getpid(), **detail))
    log(out, f"{stage} {detail}")


def read_slate(path):
    slate = json.loads(path.read_text())
    actions, labels, groups = combo24_bank.catalog()
    ids = np.asarray(slate["indices"])
    if (ids.shape != (48,) or ids.dtype.kind not in "ui" or ids[0] != 0 or len(set(ids)) != 48
            or ids.min() < 0 or ids.max() >= len(actions) or not actions[ids].any(0).all()):
        raise ValueError("冻结动作表应含首项全关的48个不同动作并覆盖24口")
    np.testing.assert_array_equal(slate["commands"], actions[ids])
    if slate["labels"] != [labels[i] for i in ids] or slate["groups"] != [groups[i] for i in ids]:
        raise ValueError("冻结动作的标签或类型与质量流量不符")
    return actions[ids], slate["groups"]


def register(out, model, slate, workers, retry_of):
    original = json.loads((slate.parent / "policy_lock.json").read_text())
    checked(slate, original["slate_sha256"])
    prior = json.loads((slate.parent / "experiment.json").read_text())
    checked(model / "model_lock.json", prior["model_lock_sha256"])
    frozen = json.loads((model / "model_lock.json").read_text())
    checked(model / "off_reference.csv", frozen["off_sha256"])
    trace = read_reference(model / "off_reference.csv", FIT_ROWS)
    actions, groups = read_slate(slate)
    sources = [Path(__file__), ROOT / "scripts/workflow.py",
               *(ROOT / f"flow_control/cli/{f}.py" for f in ("taskc_deep24", "taskb_deep24", "taskb_spatial24")),
               *(ROOT / f"flow_control/taskc/{f}.py" for f in
                 ("long_rl", "long_bank", "long_background", "combo24_rl", "combo24_gpu", "combo24_bank", "deep24_feedback")),
               *(ROOT / f"flow_control/rom/{f}.py" for f in
                 ("taskb_deep24", "taskb_spatial_refine", "taskb_spatial24", "taskb_ssnn_data"))]
    save(out / "experiment.json", dict(registered_utc=stamp(), host=socket.gethostname(), retry_of=retry_of,
         models=MODELS, train_model=TRAIN_MODEL, model=str(model), model_lock_sha256=sha256(model / "model_lock.json"),
         model_weights_sha256={"attention64.pt": frozen["heads"]["attention64"]["file_sha256"],
                               "anchor.pt": frozen["anchor_sha256"]},
         slate=str(slate), slate_sha256=sha256(slate), slate_size=len(actions), cpu_workers=workers, devices=DEVICES,
         kernel=dict(method="add causal adjacent action increments, truncated after 7 slots; training approximation",
                     slots=long_bank.K, native_dt_s=SOLVER_DT, mean_bin_dt_s=BIN_DT, archive="response_bank.npz",
                     digest_receipt="kernel_audit.json"),
         background=dict(reference=str(model / "off_reference.csv"), reference_sha256=frozen["off_sha256"],
                         fitted_rows=FIT_ROWS, interval_s_open_closed=[START, START + FIT_ROWS * SOLVER_DT],
                         fit_f64_le_sha256=hashlib.sha256(trace.astype("<f8").tobytes()).hexdigest(),
                         synthesis="six-channel empirical cross-spectrum via valid white-noise convolution",
                         splits=SPLITS, bin_dt_s=BIN_DT), slots=SLOTS, slot_s=.1, startup_history_s=.1,
         recovery_s=.3, score_duration_s=10.3, max_episode_abs_mass_kg=5.72, max_same_port_level_slots=2,
         masks="identical budget and per-port consecutive-level hold masks in every policy and control",
         modes=MODES, seeds=SEEDS, updates=UPDATES, batch_size=BATCH, learning_rate=long_rl.LEARNING_RATE,
         hidden=long_rl.HIDDEN, exploration=long_rl.EXPLORATION, gae_lambda=long_rl.LAMBDA,
         reward="paired off minus controlled population standard deviation of six-zone summed force in N over 10300 bins; potential increments telescope including terminal recovery",
         feedback="10 successive 10 ms six-zone mean force bins from preceding 100 ms, plus previous action, time and remaining budget",
         clock="separately trained with zero force observations throughout",
         selection="For each mode maximize local mean gain on 128 selection backgrounds; report attention64 for comparison. Ties go to the first seed.",
         final="frozen policies and paired off/group-balanced legal random on 256 held-out synthetic backgrounds with both training approximations",
         random_seed=RANDOM_SEED, approximation_check="whole native 103000-step open-loop replay of feedback and random episode 0 for each model; identical actions, 1 ms binned comparison",
         source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in sources}, cfd_steps=0, sealed_read=False, **FLAGS))
    shutil.copyfile(slate, out / "slate.json")
    return trace, actions, groups


def make_background(out, trace, split):
    seed, count = SPLITS[split]
    bg = long_background.backgrounds(trace, seed, count, SLOTS, dt=BIN_DT)
    audit = long_background.background_audit(trace, bg, dt=BIN_DT)
    path = out / f"background_{split}.npy"
    np.save(path, bg)
    save(out / f"background_{split}_audit.json", dict(split=split, seed=seed, sha256=sha256(path), **audit))
    return bg


def build_bank(out, model, actions, workers):
    started = time.monotonic()
    def report(done, total):
        state(out, "BUILDING_KERNELS", transitions=done, planned=total, elapsed_s=round(time.monotonic()-started, 1))
    report(0, len(actions)**2)
    kernels, initial, audit = long_bank.build(model, actions, workers, DEVICES, progress=report)
    duration = time.monotonic() - started
    path = out / "response_bank.npz"
    np.savez(path, **{f"kernels_{m}": kernels[m] for m in MODELS},
             **{f"initial_{m}": initial[m] for m in MODELS})
    save(out / "kernel_audit.json", dict(**audit, build_seconds=duration, archive_sha256=sha256(path),
                                         approximation="finite adjacent action kernels"))
    return kernels, initial


def audit_rollout(result, bg, actions, *, uncapped=False):
    seq = result["sequences"]
    if (seq.shape != (len(bg), SLOTS) or seq.dtype.kind not in "ui" or seq.min() < 0
            or seq.max() >= len(actions) or any(not np.isfinite(v).all() for v in result.values())):
        raise ValueError("评分出现无效动作或非有限值")
    u = actions[seq]
    held = (u[:,1:] != 0) & (u[:,1:] == u[:,:-1])
    mass = abs(u).sum((1,2)) * .1
    if (held[:,1:] & held[:,:-1]).any() or (not uncapped and mass.max() > 5.72 + 1e-9):
        raise ValueError("策略违反质量预算或连续脉冲时长")
    np.testing.assert_allclose(mass, result["mass_kg"], rtol=0, atol=1e-9)
    if uncapped:
        blowing, suction = long_rl.directional_mass_kg(actions)[seq].sum(1).T
        np.testing.assert_allclose(blowing, result["blowing_mass_kg"], rtol=0, atol=1e-9)
        np.testing.assert_allclose(suction, result["suction_mass_kg"], rtol=0, atol=1e-9)
    off = bg[:,long_rl.TICKS:].sum(2, dtype=np.float64).std(1)
    np.testing.assert_allclose(off, result["rms_off_N"], rtol=1e-9)
    np.testing.assert_allclose(off - result["rms_on_N"], result["gain_N"], atol=1e-6, rtol=0)


def fit_mode(out, mode, device, center, scale):
    model = json.loads((out / "experiment.json").read_text())["train_model"]
    actions, groups = read_slate(out / "slate.json")
    train = np.load(out / "background_train.npy", mmap_mode="r")
    selection = np.load(out / "background_selection.npy", mmap_mode="r")
    with np.load(out / "response_bank.npz") as f:
        kernels = {m: f[f"kernels_{m}"] for m in MODELS}
        initial = {m: f[f"initial_{m}"] for m in MODELS}
    entries, training = [], []
    for seed in SEEDS:
        def progress(row):
            status = dict(mode=mode, seed=seed, device=device, updated_utc=stamp(), **row)
            publish(out / f"state_{mode}.json", status)
            log(out, f"{mode} GPU{device} seed={seed} update={row['update']}/{UPDATES} gain_N={row['mean_sample_gain_N']:.3f}")
        weights, curve = long_rl.train(seed, train, kernels[model], initial[model], actions, groups,
                                       center, scale, device=device, updates=UPDATES, batch_size=BATCH,
                                       feedback=mode == "feedback", progress=progress)
        if curve[-1]["decisions"] != UPDATES*BATCH*SLOTS or not all(np.isfinite(v).all() for v in weights.values()):
            raise ValueError("训练未完成规定更新或策略权重包含非有限数值")
        path = out / f"{mode}_s{seed}.npz"
        np.savez(path, **weights)
        with np.load(path, allow_pickle=False) as f:
            restored = dict(f)
        scores = {}
        for m in MODELS:
            r = long_rl.rollout(restored, selection, kernels[m], initial[m], actions, groups, device=device, mode=mode)
            audit_rollout(r, selection, actions)
            scores[m] = float(r["gain_N"].mean())
        entry = dict(mode=mode, seed=seed, file=path.name, sha256=sha256(path), selection_mean_N=scores,
                     selection_N=scores[model], device=device)
        save(out / f"selection_{mode}_s{seed}.json", entry)
        rows = [dict(mode=mode, seed=seed, device=device, **r) for r in curve]
        table(out / f"training_{mode}_s{seed}.csv", rows)
        entries.append(entry)
        training.extend(rows)
        log(out, f"{mode} seed={seed} selection mean gains {scores}")
    return entries, training


def freeze(out, trace):
    state(out, "TRAINING", progress_files=[f"state_{mode}.json" for mode in MODES])
    center, scale = trace.mean(0), np.maximum(trace.std(0), 1.)
    with ProcessPoolExecutor(len(DEVICES), mp_context=mp.get_context("spawn")) as pool:
        jobs = [pool.submit(fit_mode, out, mode, device, center, scale) for mode, device in zip(MODES, DEVICES)]
        results = [job.result() for job in jobs]
    entries = [e for batch, _ in results for e in batch]
    rows = [r for _, curve in results for r in curve]
    table(out / "training.csv", rows)
    selected = {mode: max((e for e in entries if e["mode"] == mode), key=lambda e: e["selection_N"]) for mode in MODES}
    lock = dict(created_utc=stamp(), selected=selected, candidates=entries,
                sha256={f: sha256(out / f) for f in ("experiment.json", "slate.json", "kernel_audit.json",
                       "background_train_audit.json", "background_selection_audit.json")})
    publish(out / "policy_lock.json", lock)
    state(out, "POLICIES_FROZEN", seeds={m: selected[m]["seed"] for m in MODES})
    return lock


def native_check(out, model, actions, kernels, initial, results, background):
    anchor, heads, _ = load_bundle(model, [MODELS[0]])
    head = combo24_gpu.ComboHead(heads[MODELS[0]], DEVICES[0])
    rows = []
    for m in MODELS:
        for mode in ("feedback", "random"):
            sequence = results[m,mode]["sequences"][0]
            slots = np.r_[sequence, np.zeros(long_rl.TAIL, dtype=int)]
            u = np.repeat(actions[slots], long_bank.SLOT_STEPS, axis=0)
            started = time.monotonic()
            if m == "local":
                raw = anchor.predict(u)[0]
            else:
                raw = sum(head.predict_context(deep.context(anchor, part)) for part in
                          (np.maximum(u,0.), np.minimum(u,0.)))
            native = raw.reshape(-1, long_bank.BIN, 6).mean(1)
            approx = np.zeros((len(slots), long_rl.TICKS, 6), dtype=float)
            for i, a in enumerate(slots):
                block = initial[m][a] if i == 0 else kernels[m][slots[i-1],a]
                take = min(len(slots)-i, len(block))
                approx[i:i+take] += block[:take]
            approx = approx.reshape(-1,6)
            error = approx - native
            off = background[0,long_rl.TICKS:].sum(1, dtype=np.float64)
            quick_gain = off.std() - (off + approx.sum(1)).std()
            np.testing.assert_allclose(quick_gain, results[m,mode]["gain_N"][0], atol=.002, rtol=0)
            native_gain = off.std() - (off + native.sum(1)).std()
            rows.append(dict(model=m, policy=mode, episode=0, native_steps=len(raw), seconds=time.monotonic()-started,
                             six_zone_rmse_N=float(np.sqrt((error**2).mean())),
                             total_wave_rmse_N=float(np.sqrt((error.sum(1)**2).mean())),
                             quick_gain_N=quick_gain, native_gain_N=native_gain, gain_error_N=quick_gain-native_gain))
    table(out / "approximation_vs_native.csv", rows)


def score(out, model, trace, actions, groups, kernels, initial, lock):
    bg = make_background(out, trace, "final")
    results, episodes, summary, paired = {}, [], [], []
    weights = {}
    for mode, item in lock["selected"].items():
        with np.load(checked(out / item["file"], item["sha256"]), allow_pickle=False) as f:
            weights[mode] = dict(f)
    for device, m in zip(DEVICES, MODELS):
        for mode in (*MODES, "off", "random"):
            r = long_rl.rollout(weights.get(mode, {}), bg, kernels[m], initial[m], actions, groups,
                                device=device, mode=mode, seed=RANDOM_SEED)
            audit_rollout(r, bg, actions)
            if mode == "off":
                np.testing.assert_array_equal(r["gain_N"], 0.)
            results[m,mode] = r
            gain = r["gain_N"]
            summary.append(dict(model=m, policy=mode, episodes=len(gain), mean_gain_N=float(gain.mean()),
                                mean_rms_off_N=float(r["rms_off_N"].mean()), mean_rms_on_N=float(r["rms_on_N"].mean()),
                                mean_gain_pct=float((100*gain/r["rms_off_N"]).mean()), improved=int((gain > 0).sum()),
                                mean_mass_kg=float(r["mass_kg"].mean()), max_mass_kg=float(r["mass_kg"].max())))
            for i, seq in enumerate(r["sequences"]):
                episodes.append(dict(model=m, policy=mode, episode=i, gain_N=gain[i], rms_off_N=r["rms_off_N"][i],
                                     rms_on_N=r["rms_on_N"][i], mass_kg=r["mass_kg"][i],
                                     actions=" ".join(map(str, seq))))
        for mode in ("clock", "random", "off"):
            diff = results[m,"feedback"]["gain_N"] - results[m,mode]["gain_N"]
            paired.append(dict(model=m, comparison=f"feedback minus {mode}", mean_gain_difference_N=float(diff.mean()),
                               feedback_better=int((diff>0).sum()), episodes=len(diff)))
    for mode in ("clock", "random", "off"):
        np.testing.assert_array_equal(results[MODELS[0],mode]["sequences"], results[MODELS[1],mode]["sequences"])
    table(out / "rollouts.csv", episodes)
    table(out / "summary.csv", summary)
    table(out / "paired_comparisons.csv", paired)
    state(out, "CHECKING_APPROXIMATION", native_open_loop_cases=4)
    native_check(out, model, actions, kernels, initial, results, bg)
    return summary, paired


def run(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    try:
        torch.set_num_threads(1)
        model = args.model.resolve()
        trace, actions, groups = register(out, model, args.slate.resolve(), args.workers, args.retry_of)
        state(out, "PREPARING_BACKGROUNDS")
        import cupy as cp
        save(out / "devices.json", dict(cupy=cp.__version__, devices=[
            dict(device=d, name=cp.cuda.runtime.getDeviceProperties(d)["name"].decode()) for d in DEVICES]))
        for split in ("train", "selection"):
            make_background(out, trace, split)
        kernels, initial = build_bank(out, model, actions, args.workers)
        lock = freeze(out, trace)
        summary, paired = score(out, model, trace, actions, groups, kernels, initial, lock)
        files = ("policy_lock.json", "rollouts.csv", "summary.csv", "paired_comparisons.csv", "training.csv",
                 "background_final_audit.json", "approximation_vs_native.csv")
        publish(out / "quick_result.json", dict(completed_utc=stamp(), assessment="finite-kernel training approximation",
                episodes_per_policy_model=SPLITS["final"][1], selected_seeds={k:v["seed"] for k,v in lock["selected"].items()},
                summary=summary, paired_comparisons=paired, sha256={f:sha256(out / f) for f in files},
                elapsed_s=time.monotonic()-started, cfd_steps=0, sealed_read=False, **FLAGS))
        state(out, "QUICK_EVALUATION_COMPLETE", seconds=round(time.monotonic()-started,1))
    except KeyboardInterrupt:
        state(out, "STOPPED", reason="SIGINT")
        raise
    except Exception as exc:
        state(out, "FAILED", exception=repr(exc), traceback=traceback.format_exc())
        raise


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--slate", type=Path, default=COMBO / "slate.json")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--retry-of", help="前一次尝试的目录")
    args = p.parse_args(argv)
    if args.workers < len(DEVICES):
        p.error("双卡建核每张卡至少需一个进程")
    run(args)
    return 0

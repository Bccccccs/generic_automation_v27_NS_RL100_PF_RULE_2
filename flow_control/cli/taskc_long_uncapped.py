"""训练保留单槽规则、取消累计用气上限的长回合反馈策略。"""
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
from flow_control.cli import taskc_long_reserve as paired
from flow_control.cli.taskb_deep24 import checked
from flow_control.cli.taskb_spatial24 import FLAGS, ROOT, save, table
from flow_control.rom.taskb_ssnn_data import sha256
from flow_control.taskc import long_rl

CREDIT = ROOT / "artifacts/taskC_long_credit_20261127_trial01"
LOCK_FILE = "uncapped_policy_lock.json"
GAE_LAMBDA = 1.0
GROUP = "uncapped"


def register(out, previous, credit):
    original, assets, trace = paired.read_prior_inputs(previous)
    credit_lock_path = credit / "credit_policy_lock.json"
    credit_lock = json.loads(credit_lock_path.read_text())
    reference = credit_lock["selected"]["lambda100"]
    checked(credit / credit_lock["experiment_file"], credit_lock["experiment_sha256"])
    selection_policy = checked(credit / reference["file"], reference["sha256"])
    if (reference["gae_lambda"], credit_lock["gamma"], reference["feedback"], reference["prefix_limit"],
            credit_lock["total_budget_units"]) != (GAE_LAMBDA, 1., True, None, 80):
        raise ValueError("参照权重须为冻结的 5.72 kg λ=1 反馈策略")
    if (credit_lock["slate_sha256"] != assets["slate.json"]["sha256"]
            or credit_lock["model_lock_sha256"] != original["model_lock_sha256"]):
        raise ValueError("训练动作表或模型与冻结的有预算参照不符")
    paths = (Path(__file__), Path(paired.__file__), Path(prior.__file__), Path(long_rl.__file__),
             ROOT / "flow_control/taskc/combo24_rl.py", ROOT / "scripts/workflow.py")
    contract = dict(uncapped=True, remaining_units=None, feature_count=60+original["slate_size"]+1,
                    **paired.constraints(None, uncapped=True))
    save(out / "experiment.json", dict(
        registered_utc=prior.stamp(), host=socket.gethostname(), source_trial=str(previous), assets=assets,
        model=original["model"], model_lock_sha256=original["model_lock_sha256"], models=prior.MODELS,
        train_model=prior.TRAIN_MODEL, actions=original["slate_size"], slots=prior.SLOTS, slot_s=.1,
        startup_history_s=.1, recovery_slots=long_rl.TAIL, score_duration_s=10.3, training_dt_s=prior.BIN_DT,
        native_dt_s=original["kernel"]["native_dt_s"], kernel=original["kernel"], budget=contract,
        mass_unit_kg=long_rl.MASS_UNIT, gas_statistics="positive blowing mass and absolute suction mass, summed separately",
        observation="Prior 100 ms of six-zone force in ten bins, previous action, remaining time",
        initialization="The same seed supplies the same initialized weights for shared features as the capped policy.",
        gamma=1.0, gae_lambda=GAE_LAMBDA, reward=original["reward"], seeds=prior.SEEDS, updates=prior.UPDATES,
        batch_size=prior.BATCH, learning_rate=long_rl.LEARNING_RATE, exploration=long_rl.EXPLORATION,
        background_splits={s: paired.SPLITS[s] for s in ("train", "selection")}, devices=prior.DEVICES,
        selection="Maximize local mean gain on the shared 128 selection episodes; report attention64 for comparison. Ties go to the first seed.",
        reference=dict(file=str(selection_policy), sha256=reference["sha256"], selected_seed=reference["seed"],
                       selection_mean_N=reference["selection_mean_N"], gae_lambda=GAE_LAMBDA, budget_kg=5.72,
                       lock_file=str(credit_lock_path), lock_sha256=sha256(credit_lock_path), purpose="paired evaluation only"),
        handoff=dict(file=LOCK_FILE, schema_version=1, selected_key=GROUP, weight_format="trial-relative NPZ",
                     call="long_rl.decision(..., remaining_units=None, uncapped=True)"),
        source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in paths}, cfd_steps=0, sealed_read=False, **FLAGS))
    shutil.copyfile(previous / "slate.json", out / "slate.json")
    return trace


def freeze(out, previous, trace):
    files = [f"state_gpu{d}.json" for d in prior.DEVICES]
    prior.state(out, "TRAINING", progress_files=files)
    center, scale = trace.mean(0), np.maximum(trace.std(0), 1.)
    with ProcessPoolExecutor(len(prior.DEVICES), mp_context=mp.get_context("spawn")) as pool:
        jobs = [
            pool.submit(paired.fit_group, out, previous, GROUP, None, device, center, scale,
                        gae_lambda=GAE_LAMBDA, seeds=prior.SEEDS[i::len(prior.DEVICES)],
                        uncapped=True, progress_file=files[i])
            for i, device in enumerate(prior.DEVICES)
        ]
        results = [job.result() for job in jobs]
    entries = sorted((e for batch, _ in results for e in batch), key=lambda e: prior.SEEDS.index(e["seed"]))
    rows = sorted((r for _, curve in results for r in curve), key=lambda r: (r["seed"], r["update"]))
    selected = max(entries, key=lambda e: e["selection_N"])
    table(out / "training.csv", rows)
    table(out / "seed_selection.csv", [
        dict(seed=e["seed"], device=e["device"], model=m, gain_N=e["selection_mean_N"][m],
             selection_N=e["selection_N"], selected=e is selected, **e["selection_gas"][m])
        for e in entries for m in prior.MODELS])
    experiment = json.loads((out / "experiment.json").read_text())
    lock = dict(schema_version=1, created_utc=prior.stamp(), selected={GROUP: selected}, candidates=entries,
                gamma=experiment["gamma"], gae_lambda=GAE_LAMBDA, uncapped=True, budget=experiment["budget"],
                model=experiment["model"], model_lock_sha256=experiment["model_lock_sha256"], models=experiment["models"],
                slate_file="slate.json", slate_sha256=sha256(out / "slate.json"),
                experiment_file="experiment.json", experiment_sha256=sha256(out / "experiment.json"),
                seed_selection_file="seed_selection.csv", seed_selection_sha256=sha256(out / "seed_selection.csv"),
                training_sha256=sha256(out / "training.csv"), slots=prior.SLOTS, slot_s=.1,
                recovery_slots=long_rl.TAIL, total_budget_units=None, mass_unit_kg=long_rl.MASS_UNIT,
                native_decision=experiment["handoff"]["call"], reference=experiment["reference"],
                cfd_steps=0, sealed_read=False, **FLAGS)
    prior.publish(out / LOCK_FILE, lock)
    return selected


def run(out, previous, credit):
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    try:
        previous = previous.resolve()
        trace = register(out, previous, credit.resolve())
        selected = freeze(out, previous, trace)
        prior.state(out, "POLICIES_FROZEN", seed=selected["seed"], seconds=round(time.monotonic()-started, 1), lock=LOCK_FILE)
    except KeyboardInterrupt:
        prior.state(out, "STOPPED", reason="SIGINT")
        raise
    except Exception as exc:
        prior.state(out, "FAILED", exception=repr(exc), traceback=traceback.format_exc())
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--previous", type=Path, default=paired.PREVIOUS)
    parser.add_argument("--credit", type=Path, default=CREDIT)
    args = parser.parse_args(argv)
    run(args.out, args.previous, args.credit)
    return 0

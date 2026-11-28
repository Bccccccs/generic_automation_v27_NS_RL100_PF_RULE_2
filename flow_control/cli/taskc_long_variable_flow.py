"""Train continuous and discrete variable-flow policies with unrestricted hold duration."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from flow_control.cli import taskc_long_feedback as prior, taskc_long_reserve as paired
from flow_control.cli.taskb_deep24 import checked
from flow_control.cli.taskb_spatial24 import FLAGS, ROOT, save, table
from flow_control.rom.taskb_ssnn_data import sha256
from flow_control.taskc import variable_flow_bank as bank

OLD = ROOT / "artifacts/taskC_long_uncapped_20261127_trial01"
MODES = ("continuous", "discrete")
LOCK = "variable_flow_policy_lock.json"
PROFILE_FILE = "hold_profiles.npz"


def read(path):
    return json.loads(path.read_text())


def prepare(out, previous, workers):
    original, assets, _ = paired.read_prior_inputs(previous)
    baseline_file = OLD / "uncapped_policy_lock.json"
    baseline = read(baseline_file)["selected"]["uncapped"]
    baseline_weight = checked(OLD / baseline["file"], baseline["sha256"])
    chart = bank.catalogue(read(previous / "slate.json"))
    save(out / "experiment.json", dict(
        registered_utc=prior.stamp(), model=original["model"], model_lock_sha256=original["model_lock_sha256"],
        models=prior.MODELS, trained_model=prior.TRAIN_MODEL, selection_model=prior.TRAIN_MODEL,
        inputs=assets, source_trial=str(previous),
        source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in (Path(__file__), Path(bank.__file__))},
        old_policy=dict(file=str(baseline_weight), sha256=baseline["sha256"], seed=baseline["seed"],
                        lock_file=str(baseline_file), lock_sha256=sha256(baseline_file)),
        catalogue_file="catalogue.json", single_ports=24, pair_routes=len(chart["commands"])-25,
        single_flow_kg_s=[-bank.MAX_FLOW,bank.MAX_FLOW], discrete_flow_kg_s=[-1.43,-.715,0.,.715,1.43],
        hold_slot_limit=None, accumulated_mass_limit_kg=None, mass_penalty=0., off_route=0,
        slots=prior.SLOTS, slot_s=.1, recovery_slots=3, score_duration_s=10.3,
        native_dt_s=original["kernel"]["native_dt_s"], proxy_dt_s=prior.BIN_DT,
        gamma=1.0, gae_lambda=1.0, seeds=prior.SEEDS, updates=prior.UPDATES, batch_size=prior.BATCH,
        background_splits={s: paired.SPLITS[s] for s in ("train","selection")}, devices=prior.DEVICES, workers=workers,
        selection="Maximize local mean gain on the common selection bank; report attention64 for comparison. Ties go to the first seed.",
        objective="Paired off-minus-on population standard deviation of summed six-zone force across control and recovery, N.",
        proxy="Open segments persist until their specific (port, level) changes. Tables use sampled native responses and interpolated amplitude and release durations.",
        policy="Shared route categorical. Single-port amplitude uses four exact nonzero knots and, for continuous only, a clipped Gaussian with learned mean. Off encodes zero.",
        cfd_steps=0, sealed_read=False, **FLAGS))
    save(out / "catalogue.json", chart)
    return original, np.asarray(chart["commands"])


def build(out, previous, workers):
    original, commands = prepare(out, previous, workers)
    started = time.monotonic()
    def progress(completed, scheduled):
        prior.state(out, "BUILDING_HOLD_PROFILES", completed=completed, scheduled=scheduled,
                    seconds=round(time.monotonic()-started,1))
    data, mapping, attenuation, info = bank.build(original["model"], commands, workers, prior.DEVICES, progress)
    path = out / PROFILE_FILE
    np.savez(path, profile_map=mapping, attenuation=attenuation,
             **{f"on_{m}": data[m][0] for m in prior.MODELS}, **{f"release_{m}": data[m][1] for m in prior.MODELS})
    save(out / "profile_build.json", dict(**info, archive_sha256=sha256(path), catalogue_sha256=sha256(out/"catalogue.json")))
    prior.state(out, "HOLD_PROFILES_READY", seconds=round(time.monotonic()-started,1))


def train(out, previous):
    from flow_control.cli.taskc_variable_flow_train import run_training
    run_training(out, previous)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--previous", type=Path, default=paired.PREVIOUS)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--stage", choices=("bank","train","all"), default="all")
    args = p.parse_args(argv)
    if args.workers < 2:
        p.error("两张卡各需至少一个建库进程")
    out, previous = args.out.resolve(), args.previous.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.stage in ("bank","all") and (out/"experiment.json").exists():
        p.error("本次实验已登记，请使用新的输出目录")
    if args.stage in ("train","all") and (out/LOCK).exists():
        p.error("本次策略权重已经冻结")
    try:
        torch.set_num_threads(1)
        if args.stage in ("bank","all"):
            build(out, previous, args.workers)
        if args.stage in ("train","all"):
            train(out, previous)
    except KeyboardInterrupt:
        prior.state(out, "STOPPED", reason="SIGINT")
        raise
    except Exception as exc:
        prior.state(out, "FAILED", exception=repr(exc), traceback=traceback.format_exc())
        raise
    return 0

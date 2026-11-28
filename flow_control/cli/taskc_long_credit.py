"""在同一长回合反馈任务上比较两种 GAE 信用分配。"""
import argparse
import json
from pathlib import Path
import shutil
import socket
import time
import traceback

from flow_control.cli import taskc_long_feedback as prior
from flow_control.cli import taskc_long_reserve as paired
from flow_control.cli.taskb_spatial24 import FLAGS, ROOT, save, table
from flow_control.rom.taskb_ssnn_data import sha256
from flow_control.taskc import long_rl

GROUPS = {"lambda090": .90, "lambda100": 1.00}
GAMMA = 1.0
LOCK_FILE = "credit_policy_lock.json"
SCHEMA = dict(version=1, file=LOCK_FILE, selected_keys=list(GROUPS),
              weight_format="trial-relative NumPy NPZ, allow_pickle=False",
              weight_fields=["file", "sha256", "seed", "gae_lambda", "feedback", "prefix_limit"],
              action_state="whole-episode remaining budget in units, previous two actions and zero-based slot")


def register(out, previous):
    original, assets, trace = paired.read_prior_inputs(previous)
    if original["gae_lambda"] != GROUPS["lambda090"] or long_rl.LAMBDA != GROUPS["lambda090"]:
        raise ValueError("既有训练的默认 λ 与对照组不符")
    paths = (Path(__file__), Path(paired.__file__), Path(prior.__file__), Path(long_rl.__file__),
             ROOT / "flow_control/taskc/combo24_rl.py", ROOT / "scripts/workflow.py")
    save(out / "experiment.json", dict(
        registered_utc=prior.stamp(), host=socket.gethostname(), source_trial=str(previous), assets=assets,
        model=original["model"], model_lock_sha256=original["model_lock_sha256"], models=prior.MODELS,
        train_model=prior.TRAIN_MODEL, reference=original["background"]["reference"],
        reference_sha256=original["background"]["reference_sha256"], actions=original["slate_size"],
        slots=prior.SLOTS, slot_s=.1, startup_history_s=.1, recovery_slots=long_rl.TAIL, score_duration_s=10.3,
        native_dt_s=original["kernel"]["native_dt_s"], training_dt_s=prior.BIN_DT, kernel=original["kernel"],
        budget=paired.constraints(None), mass_unit_kg=long_rl.MASS_UNIT, observation=original["feedback"],
        gamma=GAMMA, groups={name: dict(gae_lambda=value) for name, value in GROUPS.items()},
        critic_target="Detached lambda return: V + GAE(lambda). At lambda=1 this is undiscounted return-to-go.",
        actor_advantage="GAE(lambda), normalized per batch, with the existing exploration mixture correction.",
        reward=original["reward"], seeds=prior.SEEDS, updates=prior.UPDATES, batch_size=prior.BATCH,
        hidden=long_rl.HIDDEN, learning_rate=long_rl.LEARNING_RATE, exploration=long_rl.EXPLORATION,
        devices=prior.DEVICES, background_splits={s: paired.SPLITS[s] for s in ("train", "selection")},
        pairing="Use identical policy initialization, background-index stream and action uniform stream within each seed.",
        selection="Maximize local mean gain on the shared 128 selection episodes; report attention64 for comparison. Ties go to the first seed.",
        handoff_schema=SCHEMA, assessment="finite-kernel training and selection; independent native closed-loop evaluation",
        source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in paths}, cfd_steps=0, sealed_read=False, **FLAGS))
    shutil.copyfile(previous / "slate.json", out / "slate.json")
    return trace


def freeze(out, previous, trace):
    settings = {name: dict(prefix_limit=None, gae_lambda=value) for name, value in GROUPS.items()}
    selected, entries = paired.fit_pairs(out, previous, trace, settings)
    table(out / "seed_selection.csv", [
        dict(group=e["group"], gae_lambda=e["gae_lambda"], seed=e["seed"],
             attention64_N=e["selection_mean_N"]["attention64"], local_N=e["selection_mean_N"]["local"],
             selection_N=e["selection_N"], selected=e["seed"] == selected[e["group"]]["seed"])
        for e in entries])
    experiment = json.loads((out / "experiment.json").read_text())
    lock = dict(schema_version=SCHEMA["version"], created_utc=prior.stamp(), selected=selected, candidates=entries,
                groups=experiment["groups"], gamma=GAMMA, model=experiment["model"],
                model_lock_sha256=experiment["model_lock_sha256"], models=experiment["models"],
                slate_file="slate.json", slate_sha256=sha256(out / "slate.json"),
                experiment_file="experiment.json", experiment_sha256=sha256(out / "experiment.json"),
                seed_selection_file="seed_selection.csv", seed_selection_sha256=sha256(out / "seed_selection.csv"),
                training_sha256=sha256(out / "training.csv"), slots=prior.SLOTS, slot_s=.1,
                recovery_slots=long_rl.TAIL, total_budget_units=long_rl.budget_units(prior.SLOTS),
                mass_unit_kg=long_rl.MASS_UNIT, native_decision="long_rl.decision(..., feedback=True, prefix_limit=None)",
                cfd_steps=0, sealed_read=False, **FLAGS)
    prior.publish(out / LOCK_FILE, lock)
    return selected


def run(out, previous):
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    try:
        previous = previous.resolve()
        trace = register(out, previous)
        selected = freeze(out, previous, trace)
        prior.state(out, "POLICIES_FROZEN", seeds={g: e["seed"] for g, e in selected.items()},
                    seconds=round(time.monotonic() - started, 1), lock=LOCK_FILE)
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
    args = parser.parse_args(argv)
    run(args.out, args.previous)
    return 0

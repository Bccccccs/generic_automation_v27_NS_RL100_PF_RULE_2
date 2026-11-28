"""Audit the exact four-slot action set in the frozen Task C B54 trial."""
import argparse
from datetime import datetime
from itertools import count
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import sys
import tempfile
import time
from zoneinfo import ZoneInfo

REPO = Path(__file__).resolve().parents[2]
HISTORICAL = REPO / "artifacts/taskC_rl_b54_20261111_trial02"
TIMEZONE = ZoneInfo("Asia/Shanghai")
BATCH_SIZE = 2048
LIMIT_S = 600
FLAGS = dict(rl_ready=False, cfd_replacement_accepted=False, validation_read=False)


def read_json(path):
    return json.loads(path.read_text())


def atomic_json(path, data):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def reserve_trial(root):
    root.mkdir(parents=True, exist_ok=True)
    date = datetime.now(TIMEZONE).strftime("%Y%m%d")
    for trial in count(1):
        path = root / f"taskC_reachability_{date}_trial{trial:02d}"
        try:
            path.mkdir()
        except FileExistsError:
            continue
        return path


class BudgetExhausted(TimeoutError):
    pass


def interrupted(signum, frame):
    raise KeyboardInterrupt


def expired(signum, frame):
    raise BudgetExhausted


def frozen_trial():
    import numpy as np
    import torch
    from flow_control.taskc.rl_trial import TrialData, PulseEpisode, action_catalog, make_network, sha256
    from flow_control.taskc.metrics import FORCES, JETS
    from flow_control.taskc.reachability import COLUMNS, ORACLE, NUMERICAL_TOL_N, RANDOM_SEED, SLOTS

    run = HISTORICAL / "run"
    config = read_json(run / "config.json")
    metadata = read_json(run / "data_contract.json")
    independent = read_json(HISTORICAL / "independent_audit.json")
    if independent["status"] != "PASSED" or independent["validation_read"]:
        raise ValueError("Historical independent audit has not passed")
    input_paths = {
        "model": Path(config["model"]), "training_csv": Path(config["dataset"]),
        "historical_config": run / "config.json", "historical_data_contract": run / "data_contract.json",
        "historical_actions": run / "actions.json", "historical_audit": HISTORICAL / "independent_audit.json",
        "historical_code_hashes": HISTORICAL / "code_sha256.json",
    }
    hashes = {name: sha256(path) for name, path in input_paths.items()}
    if (hashes["model"] != metadata["source_model_sha256"]
            or hashes["training_csv"] != metadata["source_dataset_sha256"]):
        raise ValueError("Frozen B54 model or training CSV hash mismatch")
    data = TrialData(config)
    if data.metadata() != metadata:
        raise ValueError("Reconstructed historical data contract does not match")

    source_names = (
        "scripts/workflow.py", "flow_control/cli/taskc_reachability.py",
        "flow_control/taskc/reachability.py", "flow_control/taskc/reachability_plot.py",
        "flow_control/taskc/rl_trial.py", "flow_control/taskc/environment.py",
        "flow_control/taskc/b54_adapter.py", "flow_control/taskc/metrics.py",
    )
    sources = {name: sha256(REPO / name) for name in source_names}
    historical_sources = read_json(input_paths["historical_code_hashes"])
    for name in ("flow_control/taskc/rl_trial.py", "flow_control/taskc/environment.py"):
        if sources[name] != historical_sources[name]:
            raise ValueError(f"Historical replay source hash mismatch: {name}")

    episode = PulseEpisode(data, data.train_starts[0])
    actions, labels = action_catalog()
    env = episode.env.config
    pulse_steps = round(env["control_dt_s"] / data.model.dt_s)
    if (config["episode_slots"], len(data.train_starts), len(data.dev_starts),
        len(actions), pulse_steps, data.steps, env["startup_discard_s"],
        env["reward_window_s"], data.reward_config["upward_sign"]) != (
            SLOTS, 32, 3, 13, 100, 1600, 0., env["horizon_s"], 1):
        raise ValueError("Unexpected historical action, time, split or sign contract")
    catalog = dict(labels=labels, flows_kg_s=actions.tolist(), pulse_rom_steps=pulse_steps,
                   recovery_rom_steps=3*pulse_steps, episode_slots=SLOTS)
    if catalog != read_json(input_paths["historical_actions"]):
        raise ValueError("Historical action catalog mismatch")

    policies, history = {}, {start: {} for start in data.dev_starts}
    for seed in config["seeds"]:
        seed_dir = run / f"seed_{seed}"
        checkpoint, result = seed_dir / "policy.pt", seed_dir / "result.json"
        prior = read_json(result)
        for name, path in ((f"seed_{seed}_weights", checkpoint), (f"seed_{seed}_result", result)):
            input_paths[name], hashes[name] = path, sha256(path)
        if hashes[f"seed_{seed}_weights"] != prior["checkpoint_sha256"]:
            raise ValueError(f"Historical policy checksum mismatch: {seed}")
        model = make_network(len(episode.observation()), len(actions))
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        model.eval()

        def greedy(observation, model=model):
            with torch.inference_mode():
                return int(model(torch.from_numpy(observation)).argmax().item())

        policies[seed] = greedy
        reports = prior["selected_development"]["episodes"]
        if [r["start_index"] for r in reports] != data.dev_starts:
            raise ValueError(f"Historical policy evaluation starts mismatch: {seed}")
        for report in reports:
            history[report["start_index"]][seed] = report

    contract = dict(
        **FLAGS, oracle=ORACLE, historical_config=config, historical_data_contract=metadata,
        input_paths={name: str(path) for name, path in input_paths.items()},
        input_sha256=hashes, source_sha256=sources,
        forces=list(FORCES), jets=[f"J{j:02d}" for j in JETS], actions=catalog,
        arx_output_lags=data.na, arx_input_lags=data.nb, sample_stride=data.payload["sample_stride"],
        pulse_s=pulse_steps*data.model.dt_s, recovery_s=3*pulse_steps*data.model.dt_s,
        horizon_s=env["horizon_s"], metric_window_s=[0., env["horizon_s"]],
        metric_quadrature="right_endpoint_piecewise_constant",
        metric_samples=data.steps, reference_sampling="causal_previous_hold",
        sequence_columns=list(COLUMNS), sequence_order="lexicographic, four action IDs, 0 to 12",
        sequences_per_start=13**SLOTS, batch_size=BATCH_SIZE, random_seed=RANDOM_SEED,
        numerical_tolerance_N=NUMERICAL_TOL_N,
        runtime=dict(host=platform.node(), python=sys.version.split()[0], numpy=np.__version__,
                     torch=torch.__version__, torch_threads=torch.get_num_threads(),
                     torch_interop_threads=torch.get_num_interop_threads(), device="cpu",
                     environment={key: os.environ[key] for key in THREAD_ENV + ("CUDA_VISIBLE_DEVICES",)}),
    )
    return data, contract, policies, history


def case_directory(root, split, start):
    return root / split / str(start)


def restore_cases(source, destination, splits, contract):
    from flow_control.taskc.rl_trial import sha256

    prior = read_json(source / "contract.json")
    # Require the numerical implementation and all inputs to match. Host names are provenance.
    for key in ("input_sha256", "source_sha256", "sequence_columns", "actions",
                "historical_data_contract", "numerical_tolerance_N", "random_seed"):
        if prior[key] != contract[key]:
            raise ValueError(f"Cannot resume with a different {key}")
    for split, starts in splits.items():
        for start in starts:
            old = case_directory(source, split, start)
            if not old.is_dir():
                continue
            saved = read_json(old / "checkpoint.json")
            expected = ("sequences.npz", "summary.json", "numerical_audit.json")
            if set(saved) != set(expected) or any(sha256(old / p) != saved[p] for p in expected):
                raise ValueError(f"Checkpoint hash mismatch: {old}")
            target = case_directory(destination, split, start)
            with tempfile.TemporaryDirectory(dir=target.parent, prefix=".restore-") as tmp:
                staging = Path(tmp) / "case"
                shutil.copytree(old, staging)
                staging.rename(target)


def save_case(path, result, check):
    import numpy as np
    from flow_control.taskc.rl_trial import sha256

    values, frontier, summary, audit = result
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".case-") as tmp:
        staging = Path(tmp) / "case"
        staging.mkdir()
        np.savez_compressed(staging / "sequences.npz", values=values, pareto_ids=frontier)
        atomic_json(staging / "summary.json", summary)
        atomic_json(staging / "numerical_audit.json", audit)
        atomic_json(staging / "checkpoint.json", {p.name: sha256(p) for p in staging.iterdir()})
        check()
        staging.rename(path)


def train_candidates(root, starts, actions, check):
    import numpy as np
    from flow_control.taskc.reachability import NUMERICAL_TOL_N, ORACLE

    reward = np.zeros(len(actions))
    dual_count = np.zeros(len(actions), dtype=int)
    for start in starts:
        check()
        with np.load(case_directory(root, "train", start) / "sequences.npz") as archive:
            values = archive["values"]
        reward += values[:, 6]
        dual_count += np.all(values[:, -2:] < -NUMERICAL_TOL_N, axis=1)
    selected = {"best_average_return": int(np.argmax(reward))}
    if dual_count.max():
        most_starts = np.flatnonzero(dual_count == dual_count.max())
        selected["most_double_improvement_starts"] = int(most_starts[np.argmax(reward[most_starts])])
    atomic_json(root / "train_frozen_candidates.json", dict(
        selection_scope="training_starts_only", oracle=ORACLE,
        candidates={label: dict(sequence_id=row, actions=actions[row].tolist(),
                                train_average_return=float(reward[row] / len(starts)),
                                double_improvement_train_starts=int(dual_count[row]))
                    for label, row in selected.items()},
    ))
    return selected


def aggregate(root, splits, contract, check):
    import numpy as np

    summaries, tables, audit_max = {}, {}, {}
    total_audits = 0
    for split, starts in splits.items():
        summaries[split], tables[split] = [], []
        for start in starts:
            check()
            directory = case_directory(root, split, start)
            summaries[split].append(read_json(directory / "summary.json"))
            with np.load(directory / "sequences.npz") as archive:
                deltas = archive["values"][:, -2:]
                frontier = deltas[archive["pareto_ids"]]
                tables[split].append((frontier, deltas.copy() if split == "development" else None))
            audit = read_json(directory / "numerical_audit.json")
            total_audits += len(audit)
            for record in audit:
                for metric, error in record["errors"].items():
                    audit_max[metric] = max(audit_max.get(metric, 0.), error)

    counts = {}
    for split, cases in summaries.items():
        count_both = sum(case["double_improvement_count"] for case in cases)
        total = sum(case["sequences"] for case in cases)
        counts[split] = dict(starts=len(cases), sequences=total, double_improvement_count=count_both,
                             double_improvement_fraction=count_both / total,
                             starts_with_double_improvement=sum(bool(case["double_improvement_count"])
                                                                for case in cases))
    report = dict(**FLAGS, status="COMPLETED", oracle=contract["oracle"], counts=counts, starts=summaries)
    atomic_json(root / "numerical_audit.json", dict(status="PASSED", checked_sequence_start_pairs=total_audits,
                                                  maximum_absolute_errors=audit_max))
    from flow_control.taskc.reachability_plot import plot
    plot(root, summaries, tables)
    check()
    atomic_json(root / "summary.json", report)


THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-dir", type=Path, default=REPO / "artifacts")
    parser.add_argument("--budget-s", type=float, default=LIMIT_S, help="wall seconds after benchmark (max 600)")
    parser.add_argument("--resume-from", type=Path, help="copy verified complete starts into a new trial")
    args = parser.parse_args(argv)
    if not 0 < args.budget_s <= LIMIT_S:
        parser.error("--budget-s must be positive and at most 600")
    for key in THREAD_ENV:
        os.environ[key] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import numpy as np
    import torch
    from flow_control.taskc.reachability import AuditMismatch, evaluate_start, replay, sequences, single_pulse

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    root = reserve_trial(args.artifacts_dir.resolve())
    print(root, flush=True)
    entered = time.monotonic()
    deadline = None
    benchmark = None
    splits = {}
    active = None

    def state(status, **extra):
        completed = {split: [start for start in starts if case_directory(root, split, start).is_dir()]
                     for split, starts in splits.items()}
        atomic_json(root / "state.json", dict(
            **FLAGS, status=status, pid=os.getpid(), active_start=active, completed=completed,
            planned_starts=sum(map(len, splits.values())), committed_starts=sum(map(len, completed.values())),
            budget_s=args.budget_s, total_elapsed_s=time.monotonic()-entered,
            enumeration_elapsed_s=None if deadline is None else time.monotonic()-(deadline-args.budget_s),
            benchmark=benchmark, updated_at=datetime.now(TIMEZONE).isoformat(),
            resumed_from=str(args.resume_from.resolve()) if args.resume_from else None,
            automatic_resume=False, **extra,
        ))

    def check():
        if time.monotonic() >= deadline:
            raise BudgetExhausted

    previous_term = signal.signal(signal.SIGTERM, interrupted)
    previous_alarm = signal.signal(signal.SIGALRM, expired)
    try:
        state("VERIFYING_INPUTS")
        data, contract, policies, history = frozen_trial()
        atomic_json(root / "contract.json", contract)
        splits = dict(train=data.train_starts, development=data.dev_starts)
        for split in splits:
            (root / split).mkdir()
        actions = sequences()
        np.save(root / "actions.npy", actions, allow_pickle=False)
        if args.resume_from:
            restore_cases(args.resume_from.resolve(), root, splits, contract)
        state("BENCHMARKING")
        timings = []
        benchmark_actions = [(0, 0, 0, 0)] + [single_pulse(slot, action)
                            for slot in range(4) for action in range(1, 13, 2)]
        for sequence in benchmark_actions:
            start_wall = time.monotonic()
            replay(data, data.train_starts[0], actions=sequence)
            timings.append(time.monotonic() - start_wall)
        benchmark = dict(start_index=data.train_starts[0], replay_count=len(timings),
                         elapsed_s=sum(timings), median_s=float(np.median(timings)), per_replay_s=timings)
        atomic_json(root / "benchmark.json", benchmark)
        print(f"Benchmark {len(timings)} replays: {sum(timings):.3f} s", flush=True)
        deadline = time.monotonic() + args.budget_s
        signal.setitimer(signal.ITIMER_REAL, args.budget_s)

        frozen = {}
        for split, starts in splits.items():
            for start in starts:
                check()
                target = case_directory(root, split, start)
                if target.is_dir():
                    continue
                active = dict(split=split, start_index=start)
                state("RUNNING")
                start_wall = time.monotonic()
                result = evaluate_start(data, start, actions, policies, frozen, history.get(start, {}),
                                        check, BATCH_SIZE)
                result[2]["compute_elapsed_s"] = time.monotonic() - start_wall
                save_case(target, result, check)
                print(f"{split}/{start} complete in {result[2]['compute_elapsed_s']:.2f} s", flush=True)
            if split == "train":
                frozen = train_candidates(root, starts, actions, check)
        active = None
        aggregate(root, splits, contract, check)
        signal.setitimer(signal.ITIMER_REAL, 0)
        state("COMPLETED")
        return 0
    except BudgetExhausted:
        state("TIMED_OUT")
        return 124
    except KeyboardInterrupt:
        signal.setitimer(signal.ITIMER_REAL, 0)
        state("USER_INTERRUPTED")
        return 130
    except AuditMismatch as exc:
        signal.setitimer(signal.ITIMER_REAL, 0)
        atomic_json(root / "numerical_audit_failure.json", exc.record)
        state("NUMERICAL_AUDIT_FAILED", error=str(exc))
        raise
    except Exception as exc:
        signal.setitimer(signal.ITIMER_REAL, 0)
        state("FAILED", error=str(exc))
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_alarm)
        signal.signal(signal.SIGTERM, previous_term)

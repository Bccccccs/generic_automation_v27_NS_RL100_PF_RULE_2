"""Train a causal two-decision policy from random actions on a frozen 24-port response network."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from flow_control.cli.taskb_deep24 import checked, load_bundle
from flow_control.cli.taskb_spatial24 import FLAGS, ROOT, save, table
from flow_control.rom.taskb_ssnn_data import FORCES, SOLVER_DT, sha256
from flow_control.taskc import deep24_feedback as rl


START = .6
FIT_ROWS = 18000  # (0.6, 2.4] s
LATE_ORIGINS = (2.5, 3.1, 3.7, 4.3)
SEEDS = (17, 29, 43)
NOISE = {"train": (27101, 1024), "selection": (27102, 128), "diagnostic": (27103, 512)}
MODES = ("feedback", "startup_only")
UPDATES, BATCH = 800, 96


def read_reference(path, count):
    with path.open() as stream:
        if stream.readline().strip().split(",") != ["physical_time", *FORCES]:
            raise ValueError("全关参考的列顺序不符")
        values = np.loadtxt(stream, delimiter=",", max_rows=count)
    if len(values) != count or not np.isfinite(values).all():
        raise ValueError("全关参考缺行或有非有限值")
    np.testing.assert_allclose(values[:, 0], START + SOLVER_DT*np.arange(1, count+1), atol=1e-8, rtol=0.)
    return values[:, 1:]


def action_names(index):
    labels = rl.catalog()[1]
    if index == rl.N_PAIRS:
        return " → ".join(labels[i] for i in rl.LEGACY)
    a, b = divmod(int(index), rl.N_ACTIONS)
    return f"{labels[a]} → {labels[b]}"


def save_contract(model, out):
    sources = [Path(__file__), Path(rl.__file__), ROOT/"scripts/workflow.py",
               ROOT/"flow_control/taskc/v3_rms.py", ROOT/"flow_control/rom/taskb_deep24.py",
               ROOT/"flow_control/rom/taskb_spatial_refine.py", ROOT/"flow_control/rom/taskb_spatial24.py"]
    save(out/"experiment.json", dict(registered_utc=datetime.now(timezone.utc).isoformat(),
         model=str(model.resolve()), model_lock_sha256=sha256(model/"model_lock.json"),
         trained_on=rl.HEAD, cross_check="local", background_fit_start_s=START,
         background_fit_end_s=START + FIT_ROWS*SOLVER_DT, measured_background_origins_s=LATE_ORIGINS,
         phase_transfer="add the frozen 0.6 s command response to another all-off background",
         observation="two ordered histories of ten 10 ms means of each of six loads; previous action",
         startup_only="independently trained same architecture; replace second observation by pre-actuation history",
         objective="100*(1 - population std(total controlled Fz) / population std(paired off total Fz))",
         slot_s=[.1, .1], recovery_s=.3, dt_s=SOLVER_DT, max_abs_mass_kg=.286,
         catalog=rl.catalog()[1], legacy_four_50ms=rl.LEGACY, seed=SEEDS,
         agent="episodic REINFORCE, uniform initial categorical actions, random hidden weights, Adam lr=.0015",
         entropy_weight=.05, reward_units="percentage points", updates=UPDATES, batch_size=BATCH,
         noise_banks=NOISE, per_mode_selection="maximum mean independent selection gain, ties first seed",
         fixed_selection="highest mean training gain over every legal fixed pair",
         final="fresh synthetic bank and four disjoint measured background windows, after policy lock",
         comparison="paired mean, 2.5/97.5 percentile paired bootstrap for synthetic episodes only",
         source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in sources}, **FLAGS))


def fit_policies(out, trace, responses):
    train_bg = rl.noise_bank(trace, *NOISE["train"])
    select_bg = rl.noise_bank(trace, *NOISE["selection"])
    train_r = rl.gains(train_bg.total, responses.total)
    select_r = rl.gains(select_bg.total, responses.total)
    fixed = int(train_r[:, :rl.N_PAIRS].mean(axis=0).argmax())
    table(out/"fixed_training.csv", [dict(pair=i, actions=action_names(i), gain_pct=float(g))
          for i, g in enumerate(train_r[:, :rl.N_PAIRS].mean(axis=0))])
    center, scale = trace.mean(axis=0), np.maximum(trace.std(axis=0), 1.)
    chosen, weights, records = {}, {}, []
    for mode in MODES:
        feedback = mode == "feedback"
        scores = []
        for seed in SEEDS:
            policy, log = rl.train(seed, train_bg, responses, train_r, center, scale,
                                   updates=UPDATES, batch_size=BATCH, feedback=feedback)
            idx = rl.rollout(policy, select_bg, responses, feedback=feedback)
            score = float(select_r[np.arange(len(idx)), idx].mean())
            file = out/f"{mode}_s{seed}.pt"
            torch.save(policy.state_dict(), file)
            weights[file.name] = sha256(file)
            records.extend(dict(mode=mode, seed=seed, **row) for row in log)
            scores.append(score)
            print(f"{mode} seed {seed}: selection {score:.3f}%", flush=True)
        chosen[mode] = dict(seed=SEEDS[int(np.argmax(scores))], selection_by_seed=dict(zip(SEEDS, scores)))
    table(out/"training.csv", records)
    lock = dict(created_utc=datetime.now(timezone.utc).isoformat(), chosen=chosen, fixed_pair=fixed,
                weights_sha256=weights, experiment_sha256=sha256(out/"experiment.json"))
    save(out/"policy_lock.json", lock)
    return lock


def diagnose(out, backgrounds, responses, lock):
    policies = {}
    for mode, selection in lock["chosen"].items():
        file = out/f"{mode}_s{selection['seed']}.pt"
        weight = torch.load(checked(file, lock["weights_sha256"][file.name]), weights_only=True, map_location="cpu")
        policy = rl.Policy(np.zeros(6), np.ones(6))
        policy.load_state_dict(weight)
        policies[mode] = policy.eval()
    rows, summary, comparisons = [], [], []
    for group, bg in backgrounds.items():
        n = len(bg.before)
        ids = np.arange(n)
        off = bg.total.std(axis=1)
        for name, response in responses.items():
            rewards = rl.gains(bg.total, response.total)
            pairs = {mode:rl.rollout(policy, bg, response, feedback=mode=="feedback")
                     for mode, policy in policies.items()}
            pairs.update(off=np.zeros(n, dtype=int), best_fixed=np.full(n, lock["fixed_pair"]),
                         legacy=np.full(n, rl.N_PAIRS), hindsight=rewards[:, :rl.N_PAIRS].argmax(axis=1),
                         shuffled=rl.rollout(policies["feedback"], bg, response, np.roll(ids, 1)))
            scores = {key: rewards[ids, seq] for key, seq in pairs.items()}
            scores["uniform_expected"] = rewards[:, :rl.N_PAIRS].mean(axis=1)
            # Check the fast covariance reward against a direct full-wave replay of each chosen action.
            for key, seq in pairs.items():
                controlled = bg.total + response.total[seq]
                np.testing.assert_allclose(scores[key], 100*(1.-controlled.std(axis=1)/off), atol=1e-9, rtol=0)
            for key, gain in scores.items():
                seq = pairs.get(key)
                summary.append(dict(group=group, model=name, policy=key, n=n, gain_pct=float(gain.mean()),
                                    mean_gain_N=float((gain*off/100).mean()), improved=int((gain>1e-9).sum()),
                                    worst_pct=float(gain.min()), unique_sequences=len(np.unique(seq)) if seq is not None else ""))
                for j in ids:
                    code = int(seq[j]) if seq is not None else None
                    rows.append(dict(group=group, origin_s=LATE_ORIGINS[j] if group=="measured" else "",
                                     episode=int(j), model=name, policy=key, sequence=code,
                                     actions=action_names(code) if code is not None else "",
                                     off_rms_N=off[j], controlled_rms_N=off[j]*(1.-gain[j]/100), gain_pct=gain[j]))
            rng = np.random.default_rng(992)
            boot = rng.integers(n, size=(2000,n)) if group=="noise" else None
            for other in ("startup_only", "best_fixed", "legacy", "shuffled", "uniform_expected"):
                diff = scores["feedback"] - scores[other]
                ci = np.quantile(diff[boot].mean(axis=1), [.025,.975]) if boot is not None else ("","")
                comparisons.append(dict(group=group, model=name, reference=other, difference_pp=diff.mean(),
                                        improved_over_reference=int((diff>1e-9).sum()), low_pp=ci[0], high_pp=ci[1]))
    table(out/"rollouts.csv", rows)
    table(out/"summary.csv", summary)
    table(out/"comparisons.csv", comparisons)


def run(model, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=False)
    save_contract(model, out)
    try:
        anchor, heads, model_lock = load_bundle(model, [rl.HEAD])
        file = checked(model/"off_reference.csv", model_lock["off_sha256"])
        trace = read_reference(file, FIT_ROWS)
        responses, error = rl.response_bank(anchor, heads)
        save(out/"prefix_audit.json", dict(pairs=rl.N_PAIRS, prefix_max_error_N=error,
                                           max_abs_mass_kg=.286, recovery_ticks=3000))
        lock = fit_policies(out, trace, responses[rl.HEAD])
        # Diagnostic draws and later physical backgrounds are first constructed after selection.
        full = read_reference(file, round((max(LATE_ORIGINS)-START)/SOLVER_DT) + rl.STEPS)
        windows = []
        last = FIT_ROWS
        for origin in LATE_ORIGINS:
            tick = round((origin-START)/SOLVER_DT)
            if tick-rl.HISTORY < last:
                raise ValueError("时间留出与前一个窗口重叠")
            windows.append(full[tick-rl.HISTORY:tick+rl.STEPS])
            last = tick+rl.STEPS
        backgrounds = dict(noise=rl.noise_bank(trace, *NOISE["diagnostic"]),
                           measured=rl.Backgrounds.from_windows(windows))
        diagnose(out, backgrounds, responses, lock)
        save(out/"result.json", dict(status="COMPLETED_PROXY_ONLY", sealed_read=False,
             policy_lock_sha256=sha256(out/"policy_lock.json"), summary_sha256=sha256(out/"summary.csv"),
             rollouts_sha256=sha256(out/"rollouts.csv"), comparisons_sha256=sha256(out/"comparisons.csv"), **FLAGS))
    except KeyboardInterrupt:
        save(out/"stopped.json", dict(status="INTERRUPTED", automatic_resume=False))
        raise
    except Exception as exc:
        save(out/"failure.json", dict(status="FAILED", reason=str(exc)))
        raise


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=ROOT/"artifacts/taskB_deep24_20261127_trial01/full")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    run(args.model, args.out)
    return 0

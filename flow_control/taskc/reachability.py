"""Exact finite-action enumeration for the frozen four-slot B54 trial."""
import math
from itertools import product

import numpy as np

from .metrics import statistics
from .rl_trial import PulseEpisode, action_catalog

SLOTS = 4
ACTION_COUNT = 13
NUMERICAL_TOL_N = 1e-6
RANDOM_SEED = 20261111
COLUMNS = (
    "mean_N", "rms_N", "gas_kg", "switches", "gas_cost", "switch_cost",
    "return_sum", "mean_change_N", "rms_change_N",
)
ORACLE = "模型内 oracle 上界，非因果、不可直接部署"
METRIC_TOLERANCES = dict(zip(COLUMNS[:7],
                             (NUMERICAL_TOL_N, NUMERICAL_TOL_N, 1e-12, 0., 1e-12, 1e-12, 1e-9)))


def sequences():
    return np.array(list(product(range(ACTION_COUNT), repeat=SLOTS)), dtype=np.uint8)


def sequence_id(actions):
    return sum(int(action) * ACTION_COUNT**(SLOTS - 1 - slot)
               for slot, action in enumerate(actions))


def single_pulse(slot, action):
    return tuple(action if i == slot else 0 for i in range(SLOTS))


def replay(data, start, *, actions=None, policy=None, check=lambda: None):
    episode = PulseEpisode(data, start)
    initial_action = episode.env.previous.copy()
    gas_costs, switch_costs = [], []
    for slot in range(SLOTS):
        check()
        action = actions[slot] if policy is None else policy(episode.observation())
        first = len(episode.env.logs)
        _, _, done = episode.step(int(action))
        recent = episode.env.logs[first:]
        mass = math.fsum(sum(r["actual"]) * (r["end"] - r["start"]) for r in recent)
        gas_costs.append(data.config["gas_weight_per_kg"] * mass)
        switch_costs.append(data.config["switch_weight_per_component"] *
                            sum(r["switches"] for r in recent))
        if done != (slot == SLOTS - 1):
            raise ValueError("PulseEpisode ended at an unexpected boundary")
    return episode, dict(episode.report(), gas_cost=math.fsum(gas_costs),
                         switch_cost=math.fsum(switch_costs)), initial_action


def forces(episode):
    return np.array([row["forces"] for row in episode.env.logs])


class PulseBasis:
    """Use weighted inner products of centered six-report-sum increments."""

    def __init__(self, off, low, intervals, weights, initial_action, reward, config, pulse_steps):
        self.off = off
        self.low = low
        self.weights = weights / weights.sum()
        self.reward = reward
        total = off.sum(axis=1)
        increments = low.sum(axis=2)
        self.mean = total @ self.weights
        self.mean_increment = increments @ self.weights
        centered = total - self.mean
        pulse_centered = increments - self.mean_increment[:, None]
        self.variance = (centered**2) @ self.weights
        self.cross = pulse_centered @ (self.weights * centered)
        self.gram = (pulse_centered * self.weights) @ pulse_centered.T

        self.actions, _ = action_catalog()
        self.flow = self.actions.sum(axis=1)
        self.pulse_duration = np.array([
            math.fsum(chunk[:pulse_steps]) for chunk in np.split(intervals, SLOTS)
        ])
        self.on_to_off = np.count_nonzero(self.actions, axis=1)
        self.first_switch = np.count_nonzero(self.actions != initial_action, axis=1)
        self.gas_weight = config["gas_weight_per_kg"]
        self.switch_weight = config["switch_weight_per_component"]

    @staticmethod
    def coefficients(actions):
        x = np.zeros((len(actions), SLOTS * 6))
        row, slot = np.nonzero(actions)
        action = actions[row, slot].astype(int)
        x[row, slot * 6 + (action - 1) // 2] = 1 + (action - 1) % 2
        return x

    def metrics(self, actions):
        x = self.coefficients(actions)
        mean_change = x @ self.mean_increment
        variance_change = 2 * (x @ self.cross) + np.einsum("ij,ij->i", x @ self.gram, x)
        variance = self.variance + variance_change
        if np.any(variance < -1e-12 * max(1, self.variance)):
            raise ValueError("Computed negative variance")
        rms = np.sqrt(np.maximum(variance, 0))
        denominator = rms + np.sqrt(self.variance)
        rms_change = np.divide(variance_change, denominator, out=np.zeros_like(rms),
                               where=denominator > 0)
        mean = self.mean + mean_change
        gas = self.flow[actions] @ self.pulse_duration
        switch = (self.first_switch[actions[:, 0]] + self.on_to_off[actions[:, 0]]
                  + 2 * self.on_to_off[actions[:, 1:]].sum(axis=1))
        gas_cost, switch_cost = self.gas_weight * gas, self.switch_weight * switch
        c = self.reward
        cost = (c["mean_weight"] * c["upward_sign"] * (mean - c["mean_reference_N"]) / c["mean_scale_N"]
                + c["rms_weight"] * (rms / c["rms_scale_N"])**2)
        result = np.column_stack((mean, rms, gas, switch, gas_cost, switch_cost,
                                  -cost - gas_cost - switch_cost, mean_change, rms_change))
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite sequence metrics")
        return result

    def trajectory(self, actions):
        x = self.coefficients(np.array([actions]))[0]
        return self.off + np.einsum("i,itj->tj", x, self.low)


def pareto(mean, rms):
    """IDs of all nondominated rows, including identical objective pairs."""
    order = np.lexsort((rms, mean))
    frontier = []
    best_mean, best_rms = np.inf, np.inf
    for i in order:
        if rms[i] < best_rms:
            best_mean, best_rms = mean[i], rms[i]
            frontier.append(i)
        elif rms[i] == best_rms and mean[i] == best_mean:
            frontier.append(i)
    return np.array(frontier, dtype=int)


def sequence_summary(values, actions, frontier):
    mean, rms = values[:, -2:].T
    dual = np.flatnonzero((mean < 0) & (rms < 0))
    resolved = np.flatnonzero((mean < -NUMERICAL_TOL_N) & (rms < -NUMERICAL_TOL_N))
    ids = dict(off=0, best_weighted=int(np.argmax(values[:, 6])),
               minimum_mean=int(frontier[0]), minimum_rms=int(frontier[-1]))
    for rank in (1, 2, 3):
        ids[f"pareto_quartile_{rank}"] = int(frontier[rank * (len(frontier) - 1) // 4])
    if len(dual):
        ids.update(dual_best_mean=int(dual[np.argmin(mean[dual])]),
                   dual_best_rms=int(dual[np.argmin(rms[dual])]),
                   dual_balanced=int(dual[np.argmin(np.maximum(mean[dual], rms[dual]))]))
    return dict(
        sequences=len(values), pareto_count=len(frontier),
        mean_lower_count=int(np.count_nonzero(mean < 0)),
        rms_lower_count=int(np.count_nonzero(rms < 0)),
        double_improvement_count=len(dual), double_improvement_fraction=len(dual) / len(values),
        double_improvement_count_beyond_numerical_tolerance=len(resolved),
        double_improvement_change_range_N={
            key: [float(v[dual].min()), float(v[dual].max())] if len(dual) else None
            for key, v in (("mean", mean), ("rms", rms))
        },
        near_zero_nonzero_count={
            key: int(np.count_nonzero((np.abs(v) > 0) & (np.abs(v) <= NUMERICAL_TOL_N)))
            for key, v in (("mean", mean), ("rms", rms))
        },
        representatives={key: sequence_record(values, actions, i) for key, i in ids.items()},
    )


def sequence_record(values, actions, i):
    return dict(sequence_id=int(i), actions=actions[i].tolist(), **dict(zip(COLUMNS, values[i].tolist())))


def policy_gaps(values, row, frontier):
    mean, rms = values[:, -2:].T
    m, r = mean[row], rms[row]
    return dict(
        return_gap_to_best=float(values[:, 6].max() - values[row, 6]),
        mean_gap_to_minimum_N=float(m - mean.min()),
        rms_gap_to_minimum_N=float(r - rms.min()),
        mean_gap_at_no_higher_rms_N=float(m - mean[rms <= r].min()),
        rms_gap_at_no_higher_mean_N=float(r - rms[mean <= m].min()),
        on_pareto=bool(row in frontier),
    )


def audit_replay(basis, values, direct, tags, episode=None):
    row = sequence_id(direct["actions"])
    errors = {key: abs(direct[key] - values[row, col]) for col, key in enumerate(COLUMNS[:7])}
    tolerances = METRIC_TOLERANCES
    if episode is not None:
        errors["force_trajectory_max_N"] = float(np.max(
            np.abs(forces(episode) - basis.trajectory(direct["actions"]))))
        tolerances = dict(tolerances, force_trajectory_max_N=NUMERICAL_TOL_N)
    return dict(sequence_id=row, tags=tags, direct=direct, errors=errors,
                passed=all(error <= tolerances[key] for key, error in errors.items()))


def evaluate_start(data, start, actions, policies, frozen, historical_reports, check, batch_size):
    off, off_report, initial = replay(data, start, actions=(0,) * SLOTS, check=check)
    logs = off.env.logs
    off_forces = forces(off)
    times = np.array([logs[0]["start"], *(r["end"] for r in logs)])
    widths = np.diff(times)
    lo, hi = off.env.config["startup_discard_s"], off.env.time
    weights = np.maximum(0, np.minimum(times[1:], hi) - np.maximum(times[:-1], lo))
    reference = np.array([off.env.reference.at(t, causal=True) for t in times[1:]])
    reference_report = statistics(times[:-1], times[1:], reference, (lo, hi))
    pulse_steps = round(off.env.config["control_dt_s"] / data.model.dt_s)
    if (len(logs) != data.steps or len(logs) != SLOTS * 4 * pulse_steps
            or not np.array_equal(reference, data.reference[start + 1:start + data.steps + 1])):
        raise ValueError("Unexpected episode sampling or reference endpoints")

    low, low_reports = [], []
    for slot in range(SLOTS):
        for action in range(1, ACTION_COUNT, 2):
            episode, direct, _ = replay(data, start, actions=single_pulse(slot, action), check=check)
            low.append(forces(episode) - off_forces)
            low_reports.append(direct)
    basis = PulseBasis(off_forces, np.array(low), widths, weights, initial,
                       data.reward_config, data.config, pulse_steps)
    values = np.empty((len(actions), len(COLUMNS)))
    for begin in range(0, len(actions), batch_size):
        check()
        block = slice(begin, begin + batch_size)
        values[block] = basis.metrics(actions[block])
    frontier = pareto(values[:, -2], values[:, -1])
    summary = sequence_summary(values, actions, frontier)
    summary.update(start_index=start, start_time_s=off_report["start_time_s"],
                   all_off_ROM=off_report, nojet_CFD_reference=reference_report,
                   initial_flow_kg_s=initial.tolist(),
                   low_pulse_mean_change_N=basis.mean_increment.reshape(SLOTS, 6).tolist())

    audit = {}
    def compare(direct, tags, episode=None):
        record = audit_replay(basis, values, direct, tags, episode)
        audit[record["sequence_id"]] = record
        if not record["passed"]:
            raise AuditMismatch(record)

    compare(off_report, ["off"], off)
    for direct in low_reports:
        # This direct trajectory built the low basis; still check its independently reported metrics.
        compare(direct, ["low_single"])

    requested = {}
    for slot in range(SLOTS):
        for action in range(2, ACTION_COUNT, 2):
            requested[sequence_id(single_pulse(slot, action))] = ["high_single"]
    for row in np.random.default_rng(RANDOM_SEED + start).choice(len(actions), size=8, replace=False):
        requested.setdefault(int(row), []).append("random")
    for label, record in summary["representatives"].items():
        requested.setdefault(record["sequence_id"], []).append(label)
    for label, row in frozen.items():
        requested.setdefault(row, []).append(f"train_frozen_{label}")
    for row, tags in requested.items():
        if row in audit:
            audit[row]["tags"].extend(tag for tag in tags if tag not in audit[row]["tags"])
        else:
            episode, direct, _ = replay(data, start, actions=actions[row], check=check)
            compare(direct, tags, episode)

    summary["policies"] = {}
    for seed, policy in policies.items():
        episode, direct, _ = replay(data, start, policy=policy, check=check)
        row = sequence_id(direct["actions"])
        prior = historical_reports.get(seed)
        if prior and (direct["actions"] != prior["actions"] or
                      any(abs(direct[k] - prior[k]) > 1e-8 for k in ("mean_N", "rms_N", "gas_kg", "return_sum"))
                      or direct["switches"] != prior["switches"]):
            raise AuditMismatch(dict(seed=seed, direct=direct, historical=prior))
        tags = audit.get(row, {}).get("tags", [])
        compare(direct, [*tags, f"seed_{seed}"], episode)
        summary["policies"][str(seed)] = dict(
            **sequence_record(values, actions, row), **policy_gaps(values, row, frontier),
            historical_development_match=True if prior else None,
        )
    summary["train_frozen_candidates"] = {
        label: sequence_record(values, actions, row) for label, row in frozen.items()
    }
    return values, frontier, summary, list(audit.values())


class AuditMismatch(ValueError):
    def __init__(self, record):
        super().__init__("Fast enumeration and direct PulseEpisode replay disagree")
        self.record = record

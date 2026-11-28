"""Shared temporal correction to a single-port library for two rectangular pulses."""

import numpy as np

from flow_control.rom.taskb_ssnn_data import SOLVER_DT

# Linear splines over elapsed time in the observed training horizon.
KNOTS = np.arange(33) * .025
WIDTH = 5 * len(KNOTS)


def encode(anchor, commands):
    u = np.asarray(commands, dtype=float)
    if u.ndim != 2 or u.shape[1] != 24 or not len(u) or not np.isfinite(u).all():
        raise ValueError("需要非空、有限的 24 口流量时序")
    ports = np.flatnonzero(u.any(axis=0))
    if len(ports) > 2:
        raise ValueError("当前模型最多支持两个喷口")
    pulses = []
    for j in ports:
        ticks = np.flatnonzero(u[:, j])
        q = u[ticks[0], j]
        if len(ticks) != ticks[-1] - ticks[0] + 1 or not np.all(u[ticks, j] == q):
            raise ValueError("每个口仅支持一个固定幅值的连续脉冲")
        pulses.append((ticks[0], j, q))
    base, delayed, _ = anchor.components(u)
    x = np.zeros((len(u), WIDTH))
    if len(pulses) < 2:
        return base, base, x
    (first, _, q1), (second, second_port, q2) = sorted(pulses)
    if second == first:
        delayed = np.zeros_like(base)
    elif first > 0:
        # Keep the first pulse identical to its single-port prefix, even if
        # both pulses start after the beginning of the supplied schedule.
        isolated = np.zeros_like(u)
        isolated[:, second_port] = u[:, second_port]
        delayed = anchor.components(isolated)[1]
    age = np.arange(len(u) - second) * SOLVER_DT
    lag = (second - first) * SOLVER_DT

    def basis(t):
        return np.maximum(0, 1 - abs(t[:, None] - KNOTS) / .025)

    # Both event clocks become available at the second onset. No future edge is used.
    event = basis(age)
    initial = basis(age + lag)
    strength = min(abs(q1), abs(q2)) / 1.43
    polarity = (np.sign(q1) + np.sign(q2)) / 2
    ramp = strength * (-np.expm1(-(age + SOLVER_DT) / .01))
    x[second:] = ramp[:, None] * np.column_stack((
        event, event * polarity, initial, initial * polarity, event * np.exp(-lag / .1)))
    return base, base - delayed, x


def sufficient_statistics(x, baseline, truth, off, mask):
    """One equal contribution per case. The scalar term linearizes std at the baseline."""
    take = slice(9, None, 10)
    features = x[take]
    valid = mask[take]
    a = features[valid]
    residual = (truth - baseline)[take][valid]
    total = (off + baseline)[take].sum(axis=1)
    std = total.std()
    rate = ((total - total.mean()) / max(std, 1e-12)) @ features / len(total)
    target = (off + truth)[take].sum(axis=1).std() - std
    return a.T @ a / len(a), a.T @ residual / len(a), np.outer(rate, rate), rate * target


def fit(stats, rms_weight):
    gram, rhs, rms_gram, rms_rhs = (np.mean(terms, axis=0) for terms in zip(*stats))
    gram += .001 * np.eye(WIDTH)
    wave = np.linalg.solve(gram, rhs)
    # Only the sum across the six output columns enters the RMS term. With a
    # six-zone mean-square loss the scalar normal equation has factor 6**2.
    total = np.linalg.solve(gram + 36 * rms_weight * rms_gram,
                            rhs.sum(axis=1) + 36 * rms_weight * rms_rhs)
    return wave + ((total - wave.sum(axis=1)) / 6)[:, None]

"""Learn transferable incremental jet response using contrasts between matched single-jet runs."""

import numpy as np

from flow_control.rom.taskb_ssnn_data import JETS

BIN = 100  # 10 ms at the native solver time step
BINS = 40


def flow_history(q, signed):
    channels = (np.column_stack((np.maximum(q, 0), np.maximum(-q, 0))) if signed else q[:, None]) / 1.43
    integral = np.vstack((np.zeros((1, channels.shape[1])), np.cumsum(channels, axis=0)))
    # Lag 0 is instantaneous. Each rectangular bin contains only previous samples.
    end = np.arange(len(q))[:, None] - BIN * np.arange(BINS)
    means = (integral[end.clip(min=0)] - integral[(end-BIN).clip(min=0)]) / BIN
    return np.column_stack((channels, means.reshape(len(q), -1)))


def fit(singles, signed):
    weights = []
    for j in range(len(JETS)):
        runs = [c for c in singles if c.kind == "single" and c.commands[:, j].any()]
        if len(runs) < 2:
            raise ValueError("每个标定口至少需要两条对照轨迹")
        length = max(len(c.delta[9::10]) for c in runs)
        width = (BINS+1) * (2 if signed else 1)
        x = np.zeros((len(runs), length, width))
        y = np.zeros((len(runs), length, 6))
        valid = np.zeros((len(runs), length), dtype=bool)
        for i, c in enumerate(runs):
            features = flow_history(c.commands[:, j], signed)[9::10]
            n = len(features)
            x[i, :n] = features
            y[i, :n] = c.delta[9::10]
            valid[i, :n] = c.mask[9::10]
        counts = valid.sum(axis=0)
        mask = valid & (counts >= 2)
        def center(values):
            mean = (values * valid[:, :, None]).sum(axis=0) / np.maximum(counts[:, None], 1)
            return (values - mean)[mask]
        design = center(x)
        target = center(y)
        if len(design) == 0:
            raise ValueError("缺少同刻且有效的训练对照")
        weights.append(np.linalg.solve(design.T @ design + .0001 * len(design) * np.eye(width),
                                       design.T @ target))
    return np.stack(weights)


def predict(anchor, u, weights, signed):
    u = np.asarray(u, dtype=float)
    if u.ndim != 2 or u.shape[1] != 24 or not len(u) or not np.isfinite(u).all():
        raise ValueError("需要有限的原生 24 口动作")
    ports = np.flatnonzero(u.any(axis=0))
    if len(ports) > 2 or any(j+1 not in JETS for j in ports):
        raise ValueError("仅支持六个已标定喷口中最多两口")
    starts, library, forced = [], [], []
    for j in ports:
        ticks = np.flatnonzero(u[:, j])
        if len(ticks) != ticks[-1]-ticks[0]+1 or not np.all(u[ticks,j] == u[ticks[0],j]):
            raise ValueError("每个口仅支持一次连续定流量脉冲")
        starts.append(ticks[0])
        isolated = np.zeros_like(u)
        isolated[:, j] = u[:, j]
        library.append(anchor.components(isolated)[0])
        forced.append(flow_history(u[:, j], signed) @ weights[JETS.index(j+1)])
    if len(ports) < 2:
        return library[0] if library else np.zeros((len(u), 6))
    if starts[0] == starts[1]:
        return (library[0] + library[1] + forced[0] + forced[1]) / 2
    first = int(np.argmin(starts))
    return library[first] + forced[1-first]

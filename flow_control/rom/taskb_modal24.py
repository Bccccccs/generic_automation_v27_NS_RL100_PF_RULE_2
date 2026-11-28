"""Mirror-shared six-zone readouts of stable flow-command states on the native clock."""
import numpy as np

from flow_control.rom.taskb_ssnn_memory import response_states, TIME_CONSTANTS, MODES
from flow_control.rom.taskb_ssnn_data import SOLVER_DT

N_MODES = 1 + len(TIME_CONSTANTS) + 2 * len(MODES)
LINEAR_DIM = 6 * 4 * N_MODES
RIDGE = .001
SWAP = (1, 0, 3, 2, 5, 4)


def encode(commands, geometry, zones, *, interactions=True):
    """Each receiver side sees its own and opposite sides in a common order."""
    u = np.asarray(commands, dtype=float)
    if u.ndim != 2 or u.shape[1] != 24 or not len(u) or not np.isfinite(u).all():
        raise ValueError("需要有限的 T×24 动作")
    active = np.flatnonzero(u.any(axis=0))
    pooled = np.zeros((len(u), 6, 4 * N_MODES), dtype=np.float32)
    pair = np.zeros((len(u), 6, 6), dtype=np.float32)
    slow = []
    for col in active:
        state = response_states(u[:, col:col+1] / 1.43, SOLVER_DT)
        region = zones[col]
        pooled[:, region, :2*N_MODES] += state
        pooled[:, region, 2*N_MODES:] += abs(geometry[col, 1]) * state
        if interactions:
            # Signed and absolute 20, 80 and 250 ms states, before geometry pooling.
            slow.append(state[:, 6:12])
    if len(slow) > 1:
        total = np.sum(slow, axis=0)
        for col, state in zip(active, slow):
            pair[:, zones[col]] += state * (total - state)
    def orient(tensor):
        return np.stack((tensor.reshape(len(u), -1), tensor[:, SWAP].reshape(len(u), -1)), axis=1)
    linear = orient(pooled)
    return np.concatenate((linear, orient(pair)), axis=-1) if interactions else linear


def sufficient_statistics(case, features, ticks):
    x = features[ticks].reshape(-1, features.shape[-1]).astype(float)
    y = case.delta[ticks].reshape(-1, 3, 2).transpose(0, 2, 1).reshape(-1, 3) / 1000
    return (x.T @ x) / len(x), (x.T @ y) / len(x)


def fit(stats, dimension):
    gram = np.mean([s[0][:dimension, :dimension] for s in stats], axis=0)
    target = np.mean([s[1][:dimension] for s in stats], axis=0)
    gram.flat[::dimension + 1] += RIDGE
    return np.linalg.solve(gram, target)


def decode(features, weights):
    pred = features[:, :, :len(weights)] @ weights
    return 1000 * pred.transpose(0, 2, 1).reshape(-1, 6)

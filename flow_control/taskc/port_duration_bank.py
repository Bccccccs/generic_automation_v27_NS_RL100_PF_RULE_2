"""Screen the full sparse action catalogue and build a frozen local response bank."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np
import torch

from flow_control.rom.taskb_spatial_refine import LATE_DECAY_S, LocalMemoryROM, SOLVER_DT
from flow_control.taskc import combo24_bank, variable_flow_bank as bank
from flow_control.taskc.long_native import SLOT

DURATIONS = (1, 2, 3, 4, 5, 7)
STARTS = (0, 25, 50, 75)
PAIR_QUOTA = 48
SCALES = (-1., -.5, .5, 1.)
ANCHOR = None


def _init(model):
    global ANCHOR
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ANCHOR = LocalMemoryROM.load(model)


def _pulse(command, length, leading=0):
    native = np.zeros(((leading + length + bank.TAIL) * SLOT, 24))
    native[leading * SLOT:(leading + length) * SLOT] = command
    wave = ANCHOR.predict(native)[0][leading * SLOT:]
    return wave.reshape(length + bank.TAIL, bank.TICKS, SLOT // bank.TICKS, 6).mean(2)


def _screen_pulse(job):
    command, width = job
    return np.stack([_pulse(command, width, leading).sum(2).ravel() for leading in (0, 1)])


def _build_profile(command):
    longest = _pulse(command, bank.HOLD)
    on = np.concatenate((longest[:bank.HOLD],
                         np.broadcast_to(longest[bank.HOLD - 1, -1], (1, bank.TICKS, 6))))
    releases = np.stack([_pulse(command, n)[n:] for n in range(1, bank.HOLD + 1)])
    return on, releases


def _pool(model, workers):
    return ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_init, initargs=(model,))


def screen(model, backgrounds, workers, progress):
    """All 1,200 active vectors and six widths, four timings per training background."""
    commands, labels, groups = combo24_bank.catalog()
    off = backgrounds[:, bank.TICKS:].sum(2, dtype=np.float64)
    off -= off.mean(1, keepdims=True)
    off = off.astype(np.float32)
    base_var = (off * off).mean(1, dtype=np.float64)
    n = off.shape[1]
    scores = np.empty((len(commands), len(DURATIONS), len(STARTS), len(off)), dtype=np.float32)
    scores[0].fill(0.)
    with _pool(model, workers) as pool:
        for col, width in enumerate(DURATIONS):
            count = (width + bank.TAIL) * bank.TICKS
            waves = np.stack(list(pool.map(_screen_pulse, ((q, width) for q in commands[1:]), chunksize=4)))
            for time_idx, start in enumerate(STARTS):
                wave = waves[:, int(start > 0)].astype(np.float32)
                begin = start * bank.TICKS
                extra_var = (wave * wave).sum(1, dtype=np.float64) / n - (wave.sum(1, dtype=np.float64) / n) ** 2
                cross = 2. * (wave @ off[:, begin:begin + count].T) / n
                scores[1:, col, time_idx] = np.sqrt(base_var) - np.sqrt(
                    np.maximum(base_var + extra_var[:, None] + cross, 0.))
            progress((col + 1) * (len(commands) - 1), len(DURATIONS) * (len(commands) - 1))
    if not np.isfinite(scores).all():
        raise ValueError("组合扫描出现非有限收益")
    return commands, labels, groups, scores


def shortlist(commands, groups, scores, previous):
    """Retain every single action and give each pair class and duration a quota."""
    groups = np.asarray(groups)
    rng = np.random.default_rng(281106)
    result = np.flatnonzero((groups == "off") | (groups == "single")).tolist()
    previous_vectors = {tuple(q) for q in previous}
    ranks = np.quantile(scores.reshape(len(commands), len(DURATIONS), -1), .85, axis=2)
    for group in ("same", "mixed"):
        ids = np.flatnonzero(groups == group)
        kept = [i for i in ids if tuple(commands[i]) in previous_vectors]
        eligible = np.setdiff1d(ids, kept)
        kept.extend(rng.choice(eligible, size=min(12, PAIR_QUOTA - len(kept)), replace=False).tolist())
        order = ids[np.argsort(-ranks[ids], axis=0, kind="stable")]
        for j in range(PAIR_QUOTA - len(kept)):
            kept.append(next(i for i in order[:, j % len(DURATIONS)] if i not in kept))
        result.extend(kept)
    return np.asarray(result)


def response_bank(model, commands, workers, progress):
    """Use existing variable-flow response assembly with exact discrete amplitudes."""
    pairs = commands[np.count_nonzero(commands, axis=1) == 2]
    routes = np.concatenate((np.zeros((1, 24)), bank.MAX_FLOW * np.eye(24), pairs))
    action_route = np.zeros(len(commands), dtype=np.int32)
    action_scale = np.zeros(len(commands), dtype=np.float32)
    route_lookup = {tuple(p): r for r, p in enumerate(routes) if r > 24}
    grid = [np.zeros(24)]
    mapping = np.zeros((len(routes), len(bank.GRID)), dtype=np.int32)
    for r in range(1, 25):
        for level in SCALES:
            idx = int(round((level + 1) * bank.MIDDLE))
            mapping[r, idx] = len(grid)
            grid.append(level * routes[r])
    for r in range(25, len(routes)):
        mapping[r, :] = len(grid)
        grid.append(routes[r])
    for i, row in enumerate(commands[1:], 1):
        active = np.flatnonzero(row)
        if len(active) == 1:
            action_route[i] = active[0] + 1
            action_scale[i] = row[active[0]] / bank.MAX_FLOW
        else:
            action_route[i] = route_lookup[tuple(row)]

    zero = (np.zeros((bank.HOLD + 1, bank.TICKS, 6), dtype=np.float32),
            np.zeros((bank.HOLD, bank.TAIL, bank.TICKS, 6), dtype=np.float32))
    waves = [zero]
    with _pool(model, workers) as pool:
        for i, (on, release) in enumerate(pool.map(_build_profile, grid[1:], chunksize=2), 1):
            waves.append((on.astype(np.float32), release.astype(np.float32)))
            if i % 24 == 0 or i == len(grid) - 1:
                progress(i, len(grid) - 1)
    holds = np.stack([x[0] for x in waves])
    releases = np.stack([x[1] for x in waves])
    atoms, levels = bank.atoms(routes)
    for r in range(25, len(routes)):
        columns = np.rint(bank.MIDDLE * (levels[r, :2] + 1)).astype(int)
        ids = mapping[atoms[r, :2], columns]
        pair_id = mapping[r, 0]
        holds[pair_id] -= holds[ids].sum(0)
        releases[pair_id] -= releases[ids].sum(0)
    anchor = LocalMemoryROM.load(model)
    release = anchor.memory.release_logit.sigmoid().detach().double().numpy().repeat(2)
    dt = SOLVER_DT * (SLOT // bank.TICKS)
    late = (-np.expm1(-dt * (np.arange(bank.TAIL * bank.TICKS) + .55) / LATE_DECAY_S))
    attenuation = (1. - late.reshape(bank.TAIL, bank.TICKS, 1) * release).astype(np.float32)
    result = dict(routes=routes, action_route=action_route, action_scale=action_scale,
                  on=holds, release=releases, mapping=mapping, attenuation=attenuation)
    if not all(np.isfinite(a).all() for a in result.values()):
        raise ValueError("响应库包含非有限数据")
    return result

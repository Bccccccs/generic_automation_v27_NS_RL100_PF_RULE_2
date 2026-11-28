"""Single-port response library and a causal, cross-port interaction correction."""

from __future__ import annotations

import numpy as np

from flow_control.rom.taskb_ssnn import low_pass
from flow_control.rom.taskb_ssnn_data import SOLVER_DT as DT


def fit_library(cases):
    """Keep unique signed command prefixes during activation and each observed recovery."""
    bank = {}
    for case in cases:
        if case.kind != "single":
            continue
        active = np.flatnonzero(np.any(case.commands != 0, axis=0))
        if len(active) != 1:
            raise ValueError(f"非单口训练轨迹 {case.case_id}")
        jet = active[0]
        level = case.commands[0, jet]
        width = np.count_nonzero(case.commands[:, jet])
        if not level or not np.all(case.commands[:width, jet] == level) or not case.mask[width:].all():
            raise ValueError(f"单口响应不能分解为有效前缀与完整恢复段 {case.case_id}")
        group = bank.setdefault((jet, np.sign(level)), {}).setdefault(abs(level), {})
        if width in group:
            raise ValueError(f"重复单口幅值和脉宽 {case.case_id}")
        group[width] = (case.delta[:width], case.mask[:width], case.delta[width:])
    library = {}
    for group, amplitudes in bank.items():
        library[group] = {}
        for amplitude, runs in amplitudes.items():
            on = np.full((max(runs), 6), np.nan)
            off = {}
            for width, (force, mask, recovery) in runs.items():
                on[:width][mask] = force[mask]
                off[width] = recovery
            if not np.isfinite(on).all():
                raise ValueError(f"训练单口激活段有缺失 {group}, {amplitude}")
            library[group][amplitude] = (on, off)
    if len(library) != 12:
        raise ValueError("六喷口正负两类均须有训练数据")
    return library


def interpolate_linear(grid, query, *, dose=False):
    grid = sorted(grid)
    index = np.searchsorted(grid, query)
    if index < len(grid) and grid[index] == query:
        return [(query, 1.0)]
    if index == 0 or index == len(grid):
        bound = grid[0] if index == 0 else grid[-1]
        weight = np.expm1(-query * DT / .1) / np.expm1(-bound * DT / .1) if dose else query / bound
        return [(bound, weight)]
    left, right = grid[index-1:index+1]
    fraction = (query - left) / (right - left)
    return [(left, 1 - fraction), (right, fraction)]


def predict_library(library, commands):
    """Before a closing edge the on-response depends only on elapsed active time."""
    result = np.zeros_like(commands, dtype=float)
    for jet, channel in enumerate(commands.T):
        edges = np.r_[0, 1 + np.flatnonzero(np.diff(channel)), len(channel)]
        for start, stop in zip(edges[:-1], edges[1:]):
            level = channel[start]
            if not level:
                continue
            width = stop - start
            samples = library[(jet, np.sign(level))]
            for q, aq in interpolate_linear(samples, abs(level)):
                on, releases = samples[q]
                result[start:stop] += aq * on[np.minimum(np.arange(width), len(on)-1)]
                for trained_width, aw in interpolate_linear(releases, width, dose=True):
                    response = releases[trained_width]
                    n = min(len(response), len(commands) - stop)
                    result[stop:stop+n] += aq * aw * response[:n]
                    extra = len(commands) - stop - n
                    if extra:
                        decay = np.exp(-DT * np.arange(1, extra + 1) / .05)
                        result[stop+n:] += aq * aw * decay[:, None] * response[-1]
    return result


def interaction_features(commands):
    """Cross-port products vanish exactly when only one port has ever been active."""
    u = commands / 1.43
    components = []
    for seconds in (.02, .10, .30):
        memory = low_pass(u, np.exp(-DT / seconds))
        other = np.abs(memory).sum(axis=1, keepdims=True) - np.abs(memory)
        components.extend((memory * other, np.abs(memory) * other, u * other, np.abs(u) * other))
    return np.column_stack(components)

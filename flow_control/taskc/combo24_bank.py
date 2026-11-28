"""Sparse 24-port actions and two-slot response banks on independent card-bound workers."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from itertools import combinations, product
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np
import torch

from flow_control.cli.taskb_deep24 import load_bundle
from flow_control.rom import taskb_deep24 as deep
from flow_control.rom.taskb_ssnn_data import JETS
from flow_control.taskc.deep24_feedback import HEAD, HISTORY, STEPS, binned
from flow_control.taskc.v3_rms import catalog as old_catalog

SLATE_SEED = 27143
ZONE_TOL_N = .005
SUM_TOL_N = .02
MODELS = (HEAD, 'local')


def catalog():
    vectors = [np.zeros(24)]
    labels, groups = ['off'], ['off']

    def append(slots, flows, group):
        row = np.zeros(24)
        row[list(slots)] = flows
        vectors.append(row)
        labels.append(' / '.join(f'J{i+1:02d}_{q:+g}' for i, q in zip(slots, flows)))
        groups.append(group)

    for i in range(24):
        for q in (-1.43, -.715, .715, 1.43):
            append((i,), (q,), 'single')
    for i, j in combinations(range(24), 2):
        for q, r in product((-.715, .715), repeat=2):
            append((i, j), (q, r), 'same' if q == r else 'mixed')
    return np.stack(vectors), labels, groups


def select_slate(actions, groups, train_gain_deep, train_gain_local, size=48):
    """Shared twelve legacy pulses, six stratified draws, full port coverage, then conditional ranks."""
    u = np.asarray(actions)
    groups = np.asarray(groups)
    wide, local = map(np.asarray, (train_gain_deep, train_gain_local))
    if (u.ndim != 2 or u.shape[1] != 24 or groups.shape != (len(u),)
            or wide.ndim != 2 or wide.shape != local.shape or wide.shape[1] != len(u)
            or not len(wide) or not 1 <= size <= len(u)
            or not np.isfinite(wide).all() or not np.isfinite(local).all()):
        raise ValueError('动作表、训练得分或短名单长度不符')
    joint = np.minimum(wide, local)
    # Reward actions that excel on some backgrounds under both models. Backgrounds with
    # identical scores do not contribute arbitrary top-k wins via a tied argsort.
    cutoff = np.quantile(joint, .95, axis=1, keepdims=True)
    wins = (joint > cutoff).mean(axis=0)
    high = np.quantile(joint, .85, axis=0)
    ranking = np.lexsort((np.arange(len(u)), -joint.mean(axis=0), -high, -wins))
    rng = np.random.default_rng(SLATE_SEED)
    lookup = {tuple(row): i for i, row in enumerate(u)}
    legacy = np.zeros((13, 24))
    legacy[:, np.asarray(JETS)-1] = old_catalog()[0]
    if len(lookup) != len(u) or any(tuple(row) not in lookup for row in legacy):
        raise ValueError('动作有重复或未包含既有 13 项对照')
    chosen = [lookup[tuple(row)] for row in legacy]
    # Include fixed-seed exploration independent of reward, even when score ranks differ greatly.
    for group in ('single','same','mixed'):
        candidates = np.flatnonzero((groups == group) & ~np.isin(np.arange(len(u)), chosen))
        if len(candidates) < 2:
            raise ValueError('动作组缺少可供随机探索的候选')
        chosen.extend(map(int, rng.choice(candidates, 2, replace=False)))
    covered = np.any(u[chosen] != 0, axis=0)
    while not covered.all():
        added = np.count_nonzero(u[ranking][:, ~covered], axis=1)
        if added.max() == 0:
            raise ValueError('动作域无法覆盖全部 24 口')
        idx = int(ranking[added.argmax()])
        chosen.append(idx)
        covered |= u[idx] != 0
    if len(chosen) > size:
        raise ValueError('短名单太小，无法保留既有动作、分层探索和口位覆盖')
    # Keep score-based entries from all three active groups in addition to the random entries.
    for group in ('single','same','mixed'):
        eligible = [int(i) for i in ranking if groups[i] == group and i not in chosen]
        chosen.extend(eligible[:min(2, size-len(chosen))])
    chosen.extend([int(i) for i in ranking if i not in chosen][:size-len(chosen)])
    return chosen


def _commands(first, second):
    u = np.zeros((STEPS, 24))
    u[:HISTORY] = first
    u[HISTORY:2*HISTORY] = second
    return u


class _Predictor:
    def __init__(self, model_dir, device):
        self.anchor, heads, _ = load_bundle(Path(model_dir), [HEAD])
        self.cpu_head = heads[HEAD]
        self.device = device
        self.accelerator = None
        if device != 'cpu':
            from flow_control.taskc.combo24_gpu import ComboHead
            self.accelerator = ComboHead(self.cpu_head, device)
        self.gpu_contexts = 0
        # Keep only finished predictions, not device activation tensors or full context histories.
        self.branch = lru_cache(maxsize=80)(self._branch)

    def _branch(self, first, second):
        a, b = np.frombuffer(first, dtype=np.float64), np.frombuffer(second, dtype=np.float64)
        c = deep.context(self.anchor, _commands(a, b))
        if self.accelerator is None:
            wave = deep.evaluate_head(self.cpu_head, c.zone, c.force, c.gate, c.base)
        else:
            wave = self.accelerator.predict_context(c)
            self.gpu_contexts += int(np.any(c.gate))
        return wave, c.base

    def predict(self, first, second):
        if (np.any(first > 0) or np.any(second > 0)) and (np.any(first < 0) or np.any(second < 0)):
            positive, _ = self.branch(np.maximum(first, 0.).tobytes(), np.maximum(second, 0.).tobytes())
            negative, _ = self.branch(np.minimum(first, 0.).tobytes(), np.minimum(second, 0.).tobytes())
            # The local model includes mixed-sign interactions from its original joint input.
            local = self.anchor.predict(_commands(first, second))[0]
            return positive + negative, local
        return self.branch(first.tobytes(), second.tobytes())


_worker = None
_actions = None


def _init_worker(model_dir, actions, device):
    global _worker, _actions
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _worker = _Predictor(model_dir, device)
    _actions = actions


def _audit_worker():
    def row(*entries):
        values = np.zeros(24)
        for jet, flow in entries:
            values[jet-1] = flow
        return values
    off = row()
    probes = [('off', off, off), ('calibrated', row((2,1.43)), off),
              ('new_single', row((4,-.715)), off), ('same', row((4,.715),(10,.715)), row((2,1.43))),
              ('mixed', row((10,.715),(4,-.715)), row((24,.715),(9,-.715))),
              ('reversal', row((23,-1.43)), row((23,1.43)))]
    checks = []
    for label, a, b in probes:
        native_u = _commands(a, b)
        reference = (deep.predict_heads(_worker.anchor, {HEAD:_worker.cpu_head}, native_u)[HEAD],
                     _worker.anchor.predict(native_u)[0])
        for name, expected, accelerated in zip(MODELS, reference, _worker.predict(a, b)):
            zone_error = float(np.max(abs(accelerated - expected)))
            sum_error = float(np.max(abs(accelerated.sum(1) - expected.sum(1))))
            if not (zone_error <= ZONE_TOL_N and sum_error <= SUM_TOL_N):
                raise ValueError(f'{_worker.device} {name} {label} 原生复核失败: {zone_error}, {sum_error} N')
            checks.append(dict(case=label, model=name, zone_max_N=zone_error, sum_max_N=sum_error))
    return checks


def _block(start, pairs):
    tick = time.monotonic_ns()
    initial_gpu = _worker.gpu_contexts
    count = len(pairs)
    totals = np.empty((2, count, STEPS))
    first = np.empty((2, count, 60))
    for k, (a, b) in enumerate(pairs):
        for m, curve in enumerate(_worker.predict(_actions[a], _actions[b])):
            if not np.isfinite(curve).all():
                raise ValueError('代理输出非有限数')
            totals[m, k] = curve.sum(axis=1)
            first[m, k] = binned(curve[:HISTORY])
    end = time.monotonic_ns()
    return start, totals, first, (os.getpid(), _worker.device, tick, end, _worker.gpu_contexts-initial_gpu)


def _peak(intervals):
    events = sorted([(lo, 1) for lo,hi in intervals] + [(hi,-1) for lo,hi in intervals])
    live = peak = 0
    for _, delta in events:
        live += delta
        peak = max(peak, live)
    return peak


def build_bank(model_dir, actions, pairs, workers, devices, progress=None):
    """Evaluate pair rows in input order. progress(completed_pairs, total_pairs) is optional."""
    actions = np.asarray(actions, dtype=np.float64)
    pairs = np.asarray(pairs)
    names = [str(device) for device in devices]
    names = ['cuda:'+d if d.isdigit() else d for d in names]
    if (not names or len(set(names)) != len(names) or workers < len(names)
            or any(d != 'cpu' and not (d.startswith('cuda:') and d[5:].isdigit()) for d in names)):
        raise ValueError('设备与进程数不符')
    if (pairs.ndim != 2 or pairs.shape[1] != 2 or not len(pairs) or not np.issubdtype(pairs.dtype, np.integer)
            or actions.ndim != 2 or actions.shape[1] != 24 or not np.isfinite(actions).all()
            or pairs.min() < 0 or pairs.max() >= len(actions)):
        raise ValueError('需要有效的动作表和两槽动作索引')
    n = len(pairs)
    totals = {k:np.empty((n,STEPS)) for k in MODELS}
    first = {k:np.empty((n,60)) for k in MODELS}
    context = mp.get_context('spawn')
    pools, observations = [], []
    stats = {d:dict(pairs=0, gpu_gated_contexts=0) for d in names}
    try:
        for j, device in enumerate(names):
            slots = workers // len(names) + int(j < workers % len(names))
            pool = ProcessPoolExecutor(max_workers=slots, mp_context=context, initializer=_init_worker,
                                       initargs=(str(model_dir), actions, device))
            pools.append(pool)
        checks = [pool.submit(_audit_worker) for pool in pools]
        native = {d: job.result() for d,job in zip(names,checks)}
        # Chunking bounds IPC overhead while still keeping every device busy in small runs.
        chunk = min(5, max(1, n//(workers*3)))
        jobs = [pools[j % len(pools)].submit(_block, i, pairs[i:i+chunk]) for j,i in enumerate(range(0,n,chunk))]
        completed = 0
        for job in as_completed(jobs):
            start, total_block, first_block, event = job.result()
            count = total_block.shape[1]
            for m, name in enumerate(MODELS):
                totals[name][start:start+count] = total_block[m]
                first[name][start:start+count] = first_block[m]
            pid, device, lo, hi, gpu_contexts = event
            stats[device]['pairs'] += count
            stats[device]['gpu_gated_contexts'] += gpu_contexts
            observations.append((pid,device,lo,hi))
            completed += count
            if progress is not None:
                progress(completed, n)
    finally:
        for pool in pools:
            pool.shutdown(wait=True, cancel_futures=True)
    for name in names:
        events = [e for e in observations if e[1] == name]
        stats[name].update(worker_pids=sorted({e[0] for e in events}),
                           peak_concurrent_workers=_peak([e[2:] for e in events]))
    audit = dict(pairs=n, workers=workers, per_device=stats, native_checks=native,
                 zone_tolerance_N=ZONE_TOL_N, sum_tolerance_N=SUM_TOL_N,
                 peak_concurrent_worker_rollouts=_peak([e[2:] for e in observations]))
    return totals, first, audit

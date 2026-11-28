"""Finite-memory response tables for long decisions, sampled from the frozen native 24-port ROMs."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import multiprocessing as mp
import os
import time

import numpy as np
import torch

from flow_control.cli.taskb_deep24 import load_bundle
from flow_control.rom import taskb_deep24 as deep
from flow_control.taskc.combo24_bank import MODELS, ZONE_TOL_N, SUM_TOL_N
from flow_control.taskc.deep24_feedback import HEAD

SLOT_STEPS = 1000
K = 7
BIN = 10


def _native_commands(first, second):
    u = np.zeros(((1 + K)*SLOT_STEPS, 24))
    u[:SLOT_STEPS] = first
    u[SLOT_STEPS:2*SLOT_STEPS] = second
    return u


class _Predictor:
    def __init__(self, directory, device):
        self.anchor, heads, _ = load_bundle(directory, [HEAD])
        self.head = heads[HEAD]
        self.device = device
        self.accel = None
        if device != "cpu":
            from flow_control.taskc.combo24_gpu import ComboHead
            self.accel = ComboHead(self.head, device)
        self.branch = lru_cache(maxsize=24)(self._branch)
        self.calls = 0

    def _branch(self, first, second):
        u = _native_commands(np.frombuffer(first,dtype=np.float64), np.frombuffer(second,dtype=np.float64))
        c = deep.context(self.anchor, u)
        if self.accel is None:
            curve = deep.evaluate_head(self.head, c.zone, c.force, c.gate, c.base)
        else:
            curve = self.accel.predict_context(c)
            self.calls += int(c.gate.any())
        return curve, c.base

    def predict(self, a, b):
        if (a.min()<0 or b.min()<0) and (a.max()>0 or b.max()>0):
            pos, _ = self.branch(np.maximum(a,0.).tobytes(), np.maximum(b,0.).tobytes())
            neg, _ = self.branch(np.minimum(a,0.).tobytes(), np.minimum(b,0.).tobytes())
            local = self.anchor.predict(_native_commands(a,b))[0]
            return pos+neg, local
        return self.branch(a.tobytes(),b.tobytes())


_engine = None
_actions = None


def _init(directory, actions, device):
    global _engine, _actions
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _engine = _Predictor(directory,device)
    _actions = actions


def _probes():
    off = np.zeros(24)
    a,b,m = (off.copy() for _ in range(3))
    a[1] = 1.43
    b[[4,13]] = .715
    m[[3,9]] = [-.715,.715]
    checks = []
    for label,first,second in (("off",off,off),("single",a,off),("same",b,b),("mixed_change",m,-b),
                               ("reversal",a,-a)):
        u = _native_commands(first,second)
        expected = (deep.predict_heads(_engine.anchor,{HEAD:_engine.head},u)[HEAD], _engine.anchor.predict(u)[0])
        for model, prediction, target in zip(MODELS,_engine.predict(first,second),expected):
            err = prediction-target
            zone, total = float(np.max(abs(err))),float(np.max(abs(err.sum(1))))
            if not (zone<=ZONE_TOL_N and total<=SUM_TOL_N):
                raise ValueError(f"{model} {label} 核实失败，六区误差 {zone}、合力误差 {total} N")
            checks.append(dict(probe=label,model=model,zone_max_N=zone,total_max_N=total))
    return checks


def _millisecond_bins(wave):
    return wave.reshape(K,SLOT_STEPS//BIN,BIN,6).mean(2)


def _row(i):
    started = time.monotonic_ns()
    prior_calls = _engine.calls
    a = _actions[i]
    count = len(_actions)
    first_wave = _engine.predict(a,_actions[0])
    first = np.stack([_millisecond_bins(x[:K*SLOT_STEPS]) for x in first_wave]).astype(np.float32)
    rows = np.empty((2,count,K,SLOT_STEPS//BIN,6),dtype=np.float32)
    prefix, zero = 0., 0.
    # The test includes b=off. Subtracting the native reference retains any response
    # still present from the first action while isolating the increment caused by b.
    for j,b in enumerate(_actions):
        curves = _engine.predict(a,b)
        for m,(full,single) in enumerate(zip(curves,first_wave)):
            diff = full-single
            prefix = max(prefix,float(np.max(np.abs(diff[:SLOT_STEPS]))))
            rows[m,j] = _millisecond_bins(diff[SLOT_STEPS:])
            if j==0:
                zero = max(zero,float(np.max(abs(diff))))
    if (not np.isfinite(rows).all() or not np.isfinite(first).all()
            or prefix>ZONE_TOL_N or zero>1e-7):
        raise ValueError(f"相邻动作响应核包含无效增量，前缀误差 {prefix}，全关误差 {zero}")
    tail = np.max(abs(rows[:,:,-1,-10:].sum(-1)),axis=(1,2)).tolist()
    initial_tail = np.max(abs(first[:,-1,-10:].sum(-1)),axis=1).tolist()
    return (i,first,rows,dict(device=_engine.device,pid=os.getpid(),start_ns=started,
                              end_ns=time.monotonic_ns(),gpu_gated_contexts=_engine.calls-prior_calls,
                              prefix_max_N=prefix,off_increment_max_N=zero,
                              tail_total_max_N=tail,initial_tail_total_max_N=initial_tail))


def build(model_dir, actions, workers, devices, progress=None):
    """Return kernels[model][previous,next,lag,ms,zone], initial[model][next,lag,ms,zone], audit."""
    from pathlib import Path
    actions = np.ascontiguousarray(actions,dtype=np.float64)
    devices = [f"cuda:{d}" if str(d).isdigit() else str(d) for d in devices]
    if (not devices or len(devices)!=len(set(devices)) or workers<len(devices)
            or any(d!="cpu" and not (d.startswith("cuda:") and d[5:].isdigit()) for d in devices)):
        raise ValueError("每个设备至少需要一个进程，设备须互不重复")
    if (actions.ndim!=2 or actions.shape[1]!=24 or not len(actions) or actions[0].any()
            or not np.isfinite(actions).all() or len(np.unique(actions,axis=0)) != len(actions)):
        raise ValueError("动作目录需为唯一有限24维向量且首项全关")
    count = len(actions)
    shape = (count,K,SLOT_STEPS//BIN,6)
    kernels = {m:np.empty((count,*shape),np.float32) for m in MODELS}
    initial = {m:np.empty(shape,np.float32) for m in MODELS}
    pools, records = [], []
    try:
        for j,d in enumerate(devices):
            per_device = workers//len(devices) + int(j<workers%len(devices))
            pools.append(ProcessPoolExecutor(per_device,mp_context=mp.get_context("spawn"),initializer=_init,
                                             initargs=(Path(model_dir),actions,d)))
        probes = [p.submit(_probes) for p in pools]
        audits = {d:job.result() for d,job in zip(devices,probes)}
        jobs = [pools[i%len(pools)].submit(_row,i) for i in range(count)]
        for done,job in enumerate(as_completed(jobs),1):
            i,single,row,record = job.result()
            for k,m in enumerate(MODELS):
                initial[m][i] = single[k]
                kernels[m][i] = row[k]
            records.append(record)
            if progress is not None:
                progress(done*count,count*count)
    finally:
        for pool in pools:
            pool.shutdown(wait=True,cancel_futures=True)
    active = peak = 0
    for _,sign in sorted([(r["start_ns"],1) for r in records]+[(r["end_ns"],-1) for r in records]):
        active += sign
        peak = max(peak,active)
    audit = dict(native_checks=audits,states=count,transition_count=count*count,kernel_slots=K,
                 bin_dt_s=.001,native_dt_s=.0001,slot_s=.1,peak_concurrent_workers=peak,
                 max_prefix_error_N=max(r["prefix_max_N"] for r in records),
                 max_off_increment_N=max(r["off_increment_max_N"] for r in records),
                 max_truncated_endpoint_total_N={m:max(r["tail_total_max_N"][j] for r in records)
                                                for j,m in enumerate(MODELS)},
                 max_initial_truncated_endpoint_total_N={m:max(r["initial_tail_total_max_N"][j] for r in records)
                                                        for j,m in enumerate(MODELS)},
                 devices={d:dict(pairs=count*sum(r["device"]==d for r in records),
                                 pids=sorted({r["pid"] for r in records if r["device"]==d}),
                                 gpu_gated_contexts=sum(r["gpu_gated_contexts"] for r in records if r["device"]==d))
                          for d in devices})
    return kernels,initial,audit

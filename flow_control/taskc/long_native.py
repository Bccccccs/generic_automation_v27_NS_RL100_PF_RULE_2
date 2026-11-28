"""Continuous native-clock replay of the frozen spatial ROM across 100 ms decisions."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from flow_control.cli.taskb_deep24 import load_bundle
from flow_control.rom import taskb_deep24 as deep, taskb_spatial_refine as local
from flow_control.rom.taskb_ssnn_memory import MODES, TIME_CONSTANTS
from flow_control.rom.taskb_ssnn_data import SOLVER_DT
from flow_control.taskc.combo24_gpu import ComboHead

SLOT = 1000
_T = SOLVER_DT * np.arange(1, SLOT + 1)
_RATES = np.array([-1/tau for tau in TIME_CONSTANTS] +
                  [-1/tau + 2j*np.pi*f for f, tau in MODES])
_MODAL_RETENTION = np.exp(_T[:, None, None] * _RATES[None, :, None])


@lru_cache
def _retention(tau):
    return np.exp(-_T[:, None] / tau)


class _Kernels:
    """Retain the native model's interpolation, gains and calibrated recovery curves."""
    def __init__(self, anchor):
        self.anchor = anchor
        knots = [data for group in anchor.bank.values() for data in group.values()]
        self.max_on = max(len(on) for on, _ in knots)
        release = max(len(wave) for _, curves in knots for wave in curves.values())
        self.release_length = ((release + SLOT - 1)//SLOT)*SLOT
        self.on = lru_cache(maxsize=192)(self._on)
        self.release = lru_cache(maxsize=192)(self._release)

    def _on(self, col, level):
        return self.anchor.pulse(col+1, level, self.max_on, self.max_on, True)

    def _release(self, col, level, width):
        n = width + self.release_length
        return self.anchor.pulse(col+1, level, n, width, True)[width:].copy()


class _Pulses:
    """Open segments, recent releases and exact exponential continuations of older pulses."""
    def __init__(self, kernels):
        self.kernels = kernels
        self.onset = np.zeros(24, dtype=int)
        self.previous = np.zeros(24)
        self.recent = []
        # After the longest empirical recovery, all individual curves decay with tau=.05.
        # The separate delayed term uses (1-exp(-elapsed/.08)) times the same curve.
        self.tail = np.zeros((4,6))

    def step(self, q, tick):
        changed = q != self.previous
        for j in np.flatnonzero(changed & (self.previous != 0)):
            shape = self.kernels.release(j, self.previous[j], tick-self.onset[j])
            self.recent.append((shape, 0, self.onset[j] > 0))
        self.onset[changed] = tick
        self.previous = q.copy()
        decay, late = _retention(.05), _retention(local.LATE_DECAY_S)
        base = decay * self.tail[0]
        envelope = decay * self.tail[1]
        delayed = decay * (self.tail[2] - late*self.tail[3])
        self.tail *= decay[-1, 0]
        self.tail[3] *= late[-1, 0]
        for j in np.flatnonzero(q):
            shape = self.kernels.on(j, q[j])
            age = tick - self.onset[j]
            wave = shape[-1] if age >= len(shape) else shape[np.minimum(age + np.arange(SLOT),len(shape)-1)]
            base += wave
            envelope += abs(wave)
        pending = []
        for shape, age, has_delay in self.recent:
            wave = shape[age:age+SLOT]
            base += wave
            envelope += abs(wave)
            if has_delay:
                delayed += wave * (1. - np.exp(-age*SOLVER_DT/local.LATE_DECAY_S)*late)
            age += SLOT
            if age < len(shape):
                pending.append((shape, age, has_delay))
            else:
                self.tail[0] += wave[-1]
                self.tail[1] += abs(wave[-1])
                if has_delay:
                    self.tail[2] += wave[-1]
                    self.tail[3] += np.exp(-age*SOLVER_DT/local.LATE_DECAY_S)*wave[-1]
        self.recent = pending
        return base, delayed, envelope


def _modes(state, forcing):
    """One constant-input block of the recurrence used in response_states."""
    history = forcing + (state - forcing) * _MODAL_RETENTION
    terms = (np.broadcast_to(forcing,(SLOT,1,len(forcing))), history.real,
             history[:, len(TIME_CONSTANTS):].imag)
    return np.concatenate(terms,axis=1).astype(np.float32), history[-1].copy()


class _Branch:
    def __init__(self, kernels, head, predictor):
        self.anchor = kernels.anchor
        self.head, self.predictor = head, predictor
        self.pulses = _Pulses(kernels)
        self.tick = 0
        self.live = np.zeros(24,dtype=bool)
        self.poles = {}
        self.port_state = np.zeros((len(_RATES),24),dtype=complex)
        self.global_state = np.zeros((len(_RATES),2),dtype=complex)
        self.force_state = {tau:np.zeros(6) for tau in (.005,.04)}
        jets = np.arange(1,25)
        self.novel = ~np.isin(jets,self.anchor.donors)
        donor = np.array([self.anchor.neighbors[j][0] if unseen else j for j,unseen in zip(jets,self.novel)])
        y = abs(self.anchor.geometry[:,1])
        self.moments = np.column_stack((np.ones(24),y,self.anchor.geometry[:,3],y-y[donor-1])).astype(np.float32)
        self.release = self.anchor.memory.release_logit.sigmoid().detach().double().numpy().repeat(2)

    def pole(self, key, forcing, tau):
        prev = self.poles.get(key)
        if prev is None:
            prev = np.zeros_like(forcing)
        h = forcing + (prev-forcing)*_retention(tau)
        self.poles[key] = h[-1].copy()
        return h

    def gate(self, u):
        overlap = np.zeros(SLOT)
        for sign in (1,-1):
            mag = np.maximum(sign*u,0.)
            for tau in (.04,.20):
                h = self.pole((sign,tau),mag,tau)
                overlap += np.maximum(0.,h.sum(1)-h.max(1))
        return np.tanh(3*overlap)[:,None]

    def local_features(self, u, raw):
        g = np.array([np.maximum(u,0.).sum(),np.maximum(-u,0.).sum()])
        modes, self.global_state = _modes(self.global_state,g)
        recent = self.pole("signed",u,local.LATE_DECAY_S)
        size = self.pole("absolute",abs(u),local.LATE_DECAY_S)
        region = np.arange(6)
        source = self.anchor.zones[:,None]
        station = region // 2
        geo = np.stack((recent @ (source == region),size @ np.where(source%2==region%2,1.,-1.),
                        size @ ((station - source//2)/2),np.broadcast_to(station-1,raw.shape),
                        np.tanh(raw/local.FORCE_SCALE)),axis=-1)
        extended = np.broadcast_to(modes.reshape(SLOT,1,-1),(SLOT,6,local.GLOBAL_FEATURES))
        return np.concatenate((extended,geo),axis=-1).astype(np.float32)

    def context(self, u, base, gate):
        live = np.flatnonzero(self.live)
        modes, self.port_state[:,live] = _modes(self.port_state[:,live],u[live])
        zone = np.zeros((SLOT,6,deep.POLES,4),dtype=np.float32)
        for k,j in enumerate(live):
            zone[:,self.anchor.zones[j]] += modes[:,:,k,None]*self.moments[j]
        novel = np.array([abs(u[self.novel]).sum()])
        recent = self.pole("novel",novel,.12)
        gate = np.maximum(gate,np.tanh(novel + 3*recent))
        signals = [base]
        for tau in self.force_state:
            filtered = deep.filtered_force(base,tau) + _retention(tau)*self.force_state[tau]
            self.force_state[tau] = filtered[-1].copy()
            signals.append(filtered)
        return deep.Context(zone.reshape(SLOT,6,deep.ZONE_FEATURES),
                            (np.column_stack(signals)/deep.FORCE_SCALE).astype(np.float32),
                            gate.astype(np.float32),base)

    @torch.inference_mode()
    def step(self, command):
        self.live |= command != 0
        tick = self.tick
        self.tick += SLOT
        if not self.live.any():
            return np.zeros((SLOT,6))
        raw, delayed, envelope = self.pulses.step(command,tick)
        u = command / local.FLOW_SCALE
        gate = self.gate(u)
        features = self.local_features(u,raw)
        base = raw - delayed*self.release
        if gate.any():
            correction = self.anchor.memory.multiplier(torch.from_numpy(features)).double().numpy()
            base += gate*envelope*correction
        if self.head is None:
            return base
        c = self.context(u,base,gate)
        if self.predictor is not None:
            return self.predictor.predict_context(c)
        return deep.evaluate_head(self.head,c.zone,c.force,c.gate,c.base)


class NativeRollout:
    """One trajectory. Each step observes a signed 24-vector held for exactly 1000 native ticks."""
    def __init__(self, model_dir, device, model_name="attention64"):
        self.model_name = model_name
        source = Path(model_dir)
        if model_name == "local" and source.is_file():
            self.anchor, heads = local.LocalMemoryROM.load(source), {}
        else:
            self.anchor, heads, _ = load_bundle(source, [] if model_name == "local" else [model_name])
        self.head = heads.get(model_name)
        self.predictor = ComboHead(self.head,device) if self.head is not None and device!="cpu" else None
        self.kernels = _Kernels(self.anchor)
        self.reset()

    def reset(self):
        self.branches = [_Branch(self.kernels,self.head,self.predictor)
                         for _ in range(1 if self.head is None else 2)]

    def step(self, command24):
        u = np.asarray(command24,dtype=float)
        if u.shape != (24,) or not np.isfinite(u).all():
            raise ValueError("长程原生反馈每槽需要24个有限的质量流量")
        if self.head is None:
            return self.branches[0].step(u)
        return self.branches[0].step(np.maximum(u,0.)) + self.branches[1].step(np.minimum(u,0.))


def predict_full(model_dir, device, model_name, commands_native):
    """Original whole-history context and native head, independent of the streaming recurrences."""
    u = np.asarray(commands_native,dtype=float)
    if u.ndim!=2 or u.shape[1]!=24 or not len(u) or not np.isfinite(u).all():
        raise ValueError("原生复核需要非空的 T×24 动作表")
    anchor, heads, _ = load_bundle(Path(model_dir), [] if model_name=="local" else [model_name])
    if model_name=="local":
        return anchor.predict(u)[0]
    if device=="cpu":
        return deep.predict_heads(anchor,heads,u)[model_name]
    operator = ComboHead(heads[model_name],device)
    branches = (np.maximum(u,0.),np.minimum(u,0.)) if u.min()<0<u.max() else (u,)
    return sum(operator.predict_context(deep.context(anchor,part)) for part in branches)

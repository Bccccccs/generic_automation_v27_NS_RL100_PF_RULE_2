"""Local geometric transfer and causal, damped multi-port memory for the 24-command ROM."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from flow_control.rom import taskb_spatial24 as spatial
from flow_control.rom.taskb_signed_kernel import interpolate_linear
from flow_control.rom.taskb_ssnn_data import FORCES, JETS, SOLVER_DT
from flow_control.rom.taskb_ssnn_memory import MODES, TIME_CONSTANTS, response_states

FORMAT = "taskb_local_memory_v1"
FLOW_SCALE = 1.43
FORCE_SCALE = 1000.0
LATE_DECAY_S = .08
STRIDE = 20
GAIN_EPOCHS = 80
MEMORY_EPOCHS = 90
HIDDEN = 8
GLOBAL_FEATURES = 2 * (1 + len(TIME_CONSTANTS) + 2 * len(MODES))
MEMORY_FEATURES = GLOBAL_FEATURES + 5


def neighboring_port(geometry, zones, jet, donors):
    """Align sides before comparing shapes. Prefer an observed source in the same station."""
    zone = zones[jet - 1]
    candidates = []
    for donor in donors:
        if donor == jet:
            continue
        target = geometry[jet - 1].copy()
        source_zone = zones[donor - 1]
        flip = bool((zone % 2) != (source_zone % 2))
        if flip:
            target[[1, 4, 8]] *= -1
        distance = np.linalg.norm(target - geometry[donor - 1])
        candidates.append((abs(zone // 2 - source_zone // 2), distance, flip, donor))
    _, _, flip, donor = min(candidates)
    return donor, flip


def gain_inputs(geometry, zones, jet, donor, level):
    # Scale the transverse separation by half the distance between left/right zone centers.
    dr = np.clip(2 * (abs(geometry[jet - 1, 1]) - abs(geometry[donor - 1, 1])), -1., 1.)
    station_offset = (np.arange(3) - zones[jet - 1] // 2) / 2
    q = np.full(3, np.clip(level / FLOW_SCALE, -2., 2.))
    return np.column_stack((station_offset, q, abs(q))), float(dr)


class LocalGain(nn.Module):
    """One bounded gain for each of the mirror-even and mirror-odd force components."""
    def __init__(self):
        super().__init__()
        self.coefficients = nn.Sequential(nn.Linear(3, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, 2))
        nn.init.zeros_(self.coefficients[-1].weight)
        nn.init.zeros_(self.coefficients[-1].bias)

    def forward(self, x, radial_difference):
        return torch.exp(math.log(2) * radial_difference * self.coefficients(x).tanh())


def even_odd(wave):
    return np.stack(((wave[:, ::2] + wave[:, 1::2]) / 2,
                     (wave[:, ::2] - wave[:, 1::2]) / 2), axis=-1)


def restore_sides(parts):
    mean, contrast = parts[..., 0], parts[..., 1]
    return torch.stack((mean + contrast, mean - contrast), dim=-1).flatten(-2)


def constant_pulse(n, width, level):
    command = np.zeros(n)
    command[:width] = level
    return command


def history_features(u, zones, base):
    """The regional head only sees past/current loading and command-driven modal states."""
    positive = np.maximum(u, 0.).sum(axis=1)
    negative = np.maximum(-u, 0.).sum(axis=1)
    directions = np.column_stack((positive, negative)) / FLOW_SCALE
    # response_states includes signed and absolute copies. Directions are already nonnegative.
    global_modes = response_states(directions, SOLVER_DT).reshape(len(u), -1, 4)[:, :, :2]
    global_modes = global_modes.reshape(len(u), GLOBAL_FEATURES)
    live = np.flatnonzero(u.any(axis=0))
    recent = spatial.one_pole(u[:, live] / FLOW_SCALE, LATE_DECAY_S)
    recent_size = spatial.one_pole(abs(u[:, live]) / FLOW_SCALE, LATE_DECAY_S)
    region = np.arange(6)
    station = region // 2
    source = zones[live, None]
    local_signed = recent @ (source == region)
    side_contrast = recent_size @ np.where(source % 2 == region % 2, 1., -1.)
    streamwise = recent_size @ ((station - source // 2) / 2)
    geography = np.stack((local_signed, side_contrast, streamwise,
                          np.broadcast_to(station - 1, base.shape), np.tanh(base / FORCE_SCALE)), axis=-1)
    extended_modes = np.broadcast_to(global_modes[:, None, :], (len(u), 6, GLOBAL_FEATURES))
    return np.concatenate((extended_modes, geography), axis=-1).astype(np.float32)


class RegionalMemory(nn.Module):
    def __init__(self):
        super().__init__()
        self.release_logit = nn.Parameter(torch.zeros(3))
        self.readout = nn.Sequential(nn.Linear(MEMORY_FEATURES, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, 1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def multiplier(self, x):
        return .75 * self.readout(x).squeeze(-1).tanh()

    def forward(self, base, delayed, envelope, gate, x):
        release = self.release_logit.sigmoid().repeat_interleave(2)
        return base - delayed * release + gate * envelope * self.multiplier(x)


class LocalMemoryROM:
    def __init__(self, geometry, zones, donors, bank):
        self.geometry = np.asarray(geometry, dtype=float)
        self.zones = np.asarray(zones, dtype=int)
        self.donors = tuple(donors)
        self.bank = bank
        self.gain = LocalGain()
        self.memory = RegionalMemory()
        self.flow_weights = {-1: 0., 1: 0.}
        self.neighbors = {jet: neighboring_port(self.geometry, self.zones, jet, self.donors)
                          for jet in range(1, 25)}

    def neighbor_wave(self, jet, level, n, width, *, adjusted):
        donor, flip = self.neighbors[jet]
        wave = spatial.single_wave(self.bank, constant_pulse(n, width, level), donor)
        if flip:
            wave = wave[:, spatial.SWAP]
        if not adjusted:
            return wave
        x, dr = gain_inputs(self.geometry, self.zones, jet, donor, level)
        with torch.inference_mode():
            gains = self.gain(spatial.as_tensor(x), dr).double()
            return restore_sides(torch.from_numpy(even_odd(wave)) * gains).numpy()

    def flow_terms(self, jet, level, n, width, available):
        """Companion curvature relative to interpolation on the target port's flux knots."""
        sign = int(np.sign(level))
        own = np.zeros((n, 6))
        curvature = self.neighbor_wave(jet, level, n, width, adjusted=True)
        for q, w in interpolate_linear(available, abs(level)):
            query = constant_pulse(n, width, sign * q)
            own += w * spatial.single_wave(self.bank, query, jet)
            curvature -= w * self.neighbor_wave(jet, sign * q, n, width, adjusted=True)
        return own, curvature

    def pulse(self, jet, level, n, width, adjusted):
        if jet not in self.donors:
            return self.neighbor_wave(jet, level, n, width, adjusted=adjusted)
        sign = int(np.sign(level))
        knots = self.bank[(JETS.index(jet), sign)]
        if adjusted and abs(level) not in knots and self.flow_weights[sign] > 0:
            base, correction = self.flow_terms(jet, level, n, width, knots)
            return base + self.flow_weights[sign] * correction
        return spatial.single_wave(self.bank, constant_pulse(n, width, level), jet)

    def components(self, commands, *, adjusted=True):
        u = np.asarray(commands, dtype=float)
        if u.ndim != 2 or u.shape[1] != 24 or not len(u) or not np.isfinite(u).all():
            raise ValueError("动作须为非空、有限的 T×24 质量流量时序")
        base = np.zeros((len(u), 6))
        delayed = np.zeros_like(base)
        envelope = np.zeros_like(base)
        for j in np.flatnonzero(u.any(axis=0)):
            edges = np.r_[0, 1 + np.flatnonzero(np.diff(u[:, j])), len(u)]
            for start, stop in zip(edges[:-1], edges[1:]):
                level = u[start, j]
                if level == 0:
                    continue
                width = stop - start
                wave = self.pulse(int(j + 1), level, len(u) - start, width, adjusted)
                base[start:] += wave
                envelope[start:] += abs(wave)
                if start > 0 and stop < len(u):
                    seconds = SOLVER_DT * np.arange(1, len(u) - stop + 1)
                    delayed[stop:] += wave[width:] * (-np.expm1(-seconds / LATE_DECAY_S))[:, None]
        return base, delayed, envelope

    @torch.inference_mode()
    def predict(self, commands):
        u = np.asarray(commands, dtype=float)
        base, delayed, envelope = self.components(u)
        _, gate = spatial.interaction_inputs(u)
        release = self.memory.release_logit.sigmoid().double().numpy().repeat(2)
        prediction = base - delayed * release
        if gate.any():
            features = torch.from_numpy(history_features(u, self.zones, base))
            correction = self.memory.multiplier(features).double().numpy()
            prediction += gate * envelope * correction
        return prediction, base

    def save(self, file: Path):
        bank = {key: {q: (torch.from_numpy(on), {n: torch.from_numpy(off) for n, off in releases.items()})
                      for q, (on, releases) in levels.items()} for key, levels in self.bank.items()}
        torch.save(dict(format=FORMAT, dt=SOLVER_DT, inputs=list(range(1, 25)), outputs=list(FORCES),
                        geometry=torch.from_numpy(self.geometry), zones=torch.from_numpy(self.zones),
                        donors=list(self.donors), bank=bank, flow_weights=self.flow_weights,
                        gain=self.gain.state_dict(), memory=self.memory.state_dict()), file)

    @classmethod
    def load(cls, file: Path):
        p = torch.load(file, map_location="cpu", weights_only=True)
        if (p["format"] != FORMAT or p["dt"] != SOLVER_DT or p["inputs"] != list(range(1, 25))
                or tuple(p["outputs"]) != FORCES):
            raise ValueError("模型格式、原生时间步或输入输出顺序不符")
        bank = {key: {q: (on.numpy(), {n: off.numpy() for n, off in releases.items()})
                      for q, (on, releases) in levels.items()} for key, levels in p["bank"].items()}
        model = cls(p["geometry"].numpy(), p["zones"].numpy(), p["donors"], bank)
        model.gain.load_state_dict(p["gain"])
        model.memory.load_state_dict(p["memory"])
        model.flow_weights = p["flow_weights"]
        model.gain.eval()
        model.memory.eval()
        return model


def valid_ticks(case):
    ticks = np.flatnonzero(case.mask & ((np.arange(len(case.mask)) + 1) % STRIDE == 0))
    if not len(ticks):
        raise ValueError(f"没有可训练时间点 {case.case_id}")
    return ticks


def sample_batch(items):
    """Pad unequal trajectories with zero sample weights; each case contributes once."""
    return [pad_sequence([spatial.as_tensor(v) for v in column], batch_first=True) for column in zip(*items)]


def targets(case, ref, ticks):
    tail = ticks >= len(case.commands) - 1000
    return (case.delta[ticks] / FORCE_SCALE, ref[ticks] / FORCE_SCALE,
            np.ones(len(ticks)) / len(ticks), tail / max(1, tail.sum()))


def trajectory_loss(pred, truth, off, weight, late_weight):
    diff = pred - truth
    wave = .8 * diff.square().mean(-1) + .2 * diff.sum(-1).square() / 6
    full = (weight * wave).sum(-1)
    late = (late_weight * wave).sum(-1)
    total = (pred + off).sum(-1)
    target = (truth + off).sum(-1)
    mean = (total * weight).sum(-1, keepdim=True)
    mean_obs = (target * weight).sum(-1, keepdim=True)
    rms = ((weight * (total - mean).square()).sum(-1) + 1e-9).sqrt()
    rms_obs = ((weight * (target - mean_obs).square()).sum(-1) + 1e-9).sqrt()
    stats = ((mean - mean_obs).flatten().square() + (rms - rms_obs).square()) / 2
    return (.65 * full + .20 * late + .15 * stats).mean()


def fit_spatial(model, singles, ref):
    waves, features, radial, items = [], [], [], []
    for c in singles:
        jet, = spatial.participants(c)
        donor, _ = model.neighbors[jet]
        if model.zones[jet - 1] // 2 != model.zones[donor - 1] // 2:
            continue
        q = c.commands[:, JETS.index(jet)]
        idx = valid_ticks(c)
        wave = model.neighbor_wave(jet, q[0], len(q), np.count_nonzero(q), adjusted=False)
        waves.append(spatial.as_tensor(even_odd(wave[idx] / FORCE_SCALE)))
        x, dr = gain_inputs(model.geometry, model.zones, jet, donor, q[0])
        features.append(x)
        radial.append(dr)
        items.append(targets(c, ref, idx))
    if not items:
        return []
    basis = pad_sequence(waves, batch_first=True)
    x = spatial.as_tensor(np.stack(features))
    dr = spatial.as_tensor(radial)[:, None, None]
    target = sample_batch(items)
    optimizer = torch.optim.Adam(model.gain.parameters(), lr=.015)
    losses = []
    for _ in range(GAIN_EPOCHS):
        gains = model.gain(x, dr)
        pred = restore_sides(basis * gains[:, None])
        loss = trajectory_loss(pred, *target) + .008 * (gains - 1).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return losses


def fit_flow_weights(model, singles):
    numerator = {-1: 0., 1: 0.}
    denominator = {-1: 0., 1: 0.}
    for c in singles:
        jet, = spatial.participants(c)
        column = JETS.index(jet)
        q = c.commands[:, column]
        sign = int(np.sign(q[0]))
        other = set(model.bank[(column, sign)]) - {abs(q[0])}
        if not other:
            continue
        base, curve = model.flow_terms(jet, q[0], len(q), np.count_nonzero(q), other)
        idx = valid_ticks(c)
        err = (c.delta[idx] - base[idx]) / FORCE_SCALE
        shape = curve[idx] / FORCE_SCALE
        numerator[sign] += .8 * (err * shape).mean() + .2 * (err.sum(1) * shape.sum(1)).mean() / 6
        denominator[sign] += .8 * (shape ** 2).mean() + .2 * (shape.sum(1) ** 2).mean() / 6 + .002
    for sign in numerator:
        model.flow_weights[sign] = float(np.clip(numerator[sign] / max(denominator[sign], 1e-12), 0, 1))


def fit_dynamics(model, multi, ref):
    items = []
    for c in multi:
        u = spatial.pack_commands(c.commands)
        base, delayed, envelope = model.components(u)
        _, gate = spatial.interaction_inputs(u)
        idx = valid_ticks(c)
        x = history_features(u, model.zones, base)
        items.append((base[idx] / FORCE_SCALE, delayed[idx] / FORCE_SCALE, envelope[idx] / FORCE_SCALE,
                      gate[idx], x[idx], *targets(c, ref, idx)))
    if not items:
        raise ValueError("跨口动态需要多口训练工况")
    base, delayed, envelope, gate, x, *target = sample_batch(items)
    optimizer = torch.optim.Adam(model.memory.parameters(), lr=.012)
    losses = []
    for _ in range(MEMORY_EPOCHS):
        pred = model.memory(base, delayed, envelope, gate, x)
        loss = trajectory_loss(pred, *target) + .004 * (pred - base).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return losses


def train(cases, ref, geometry, zones, donors, seed=29, *, single_only=False):
    if any(not spatial.participants(c).issubset(donors) for c in cases):
        raise ValueError("训练数据出现留出的喷口")
    singles = [c for c in cases if c.kind == "single"]
    torch.manual_seed(seed)
    model = LocalMemoryROM(geometry, zones, donors, spatial.response_bank(singles, donors))
    spatial_loss = fit_spatial(model, singles, ref)
    fit_flow_weights(model, singles)
    memory_loss = [] if single_only else fit_dynamics(model, [c for c in cases if c.kind != "single"], ref)
    return model, dict(spatial_loss=spatial_loss, memory_loss=memory_loss, flow_weights=model.flow_weights,
                       delayed_release_fraction=model.memory.release_logit.sigmoid().detach().tolist())

"""A 24-command causal response operator with shared geometric routing and a multi-port memory correction."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from flow_control.rom.taskb_signed_kernel import predict_library
from flow_control.rom.taskb_ssnn_data import FORCES, JETS, SOLVER_DT

SWAP = [1, 0, 3, 2, 5, 4]
ROUTES = 12
MEMORIES = 10
HIDDEN = 8
TRAIN_STRIDE = 10
EPOCHS = 80
SEED = 29


def as_tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


def pack_commands(commands: np.ndarray) -> np.ndarray:
    """Expand the six historically instrumented action channels at their physical indices."""
    u = np.zeros((len(commands), 24))
    u[:, np.asarray(JETS) - 1] = commands
    return u


def participants(case) -> set[int]:
    return {JETS[i] for i in np.flatnonzero(case.commands.any(axis=0))}


def response_bank(cases, donors):
    """Assemble single-port prefix observations and separate releases using only eligible cases."""
    pulses = {}
    for case in cases:
        if case.kind != "single":
            continue
        jet, = participants(case)
        idx = JETS.index(jet)
        q = case.commands[:, idx]
        level = float(q[0])
        width = np.count_nonzero(q)
        if (jet not in donors or not level or not np.all(q[:width] == level)
                or width == len(q) or not case.mask[width:].all()):
            raise ValueError(f"单口波形或留口合同不符 {case.case_id}")
        group = pulses.setdefault((idx, int(np.sign(level)), abs(level)), {})
        if width in group:
            raise ValueError(f"重复单口工况 {case.case_id}")
        group[width] = (case.delta[:width], case.mask[:width], case.delta[width:])
    bank = {}
    for (idx, sign, magnitude), group in pulses.items():
        on = np.full((max(group), 6), np.nan)
        releases = {}
        for width, (start, mask, off) in group.items():
            on[:width][mask] = start[mask]
            releases[int(width)] = off.copy()
        if not np.isfinite(on).all():
            raise ValueError("允许的供体缺少一段激活命令前缀")
        bank.setdefault((idx, sign), {})[magnitude] = (on, releases)
    if set(bank) != {(JETS.index(j), s) for j in donors for s in (-1, 1)}:
        raise ValueError("供体未覆盖正负流量")
    return bank


def one_pole(levels, seconds):
    """Exact constant-input segments of a stable one-pole filter on the native time grid."""
    retention = np.exp(-SOLVER_DT * np.arange(1, len(levels) + 1) / seconds)
    out = np.empty_like(levels, dtype=float)
    for col, u in enumerate(levels.T):
        edges = np.r_[0, np.flatnonzero(np.diff(u)) + 1, len(u)]
        state = 0.
        for start, stop in zip(edges[:-1], edges[1:]):
            out[start:stop, col] = u[start] + (state-u[start]) * retention[:stop-start]
            state = out[stop-1, col]
    return out


def interaction_inputs(u):
    active = u[:, u.any(axis=0)] / 1.43
    if active.shape[1] < 2:
        return np.zeros((len(u), MEMORIES)), np.zeros((len(u), 1))
    features, overlaps = [], []
    for direction in (1., -1.):
        magnitude = np.maximum(direction * active, 0)
        features.append(magnitude.sum(axis=1))
        for seconds in (.04, .20):
            memory = one_pole(magnitude, seconds)
            total = memory.sum(axis=1)
            other = np.maximum(0., total-memory.max(axis=1))
            features.extend((total, other))
            overlaps.append(other)
    # Historical training has no simultaneous mixed-sign pairs. Permit correction
    # only where distinct ports have same-sign history; retain pure mixed pairs as additive.
    gate = np.tanh(3 * np.sum(overlaps, axis=0))
    return np.stack(features, axis=1), gate[:, None]


def single_wave(bank, channel, donor):
    u = np.zeros((len(channel), len(JETS)))
    u[:, JETS.index(donor)] = channel
    return predict_library(bank, u)


def routing_inputs(features, zones, query, donors):
    local = features[query-1]
    mirrored = local.copy()
    mirrored[[1, 4, 8]] *= -1
    keys, differences = [], []
    for jet in donors:
        for flip, point in enumerate((local, mirrored)):
            zone = zones[query-1] ^ flip
            distance = abs(int(zone)//2 - int(zones[jet-1])//2)
            opposite = (zone % 2) != (zones[jet-1] % 2)
            diff = np.abs(point-features[jet-1])
            keys.append((jet, flip))
            differences.append(np.r_[diff, distance, opposite])
    values = np.stack(differences)
    prior = -4 * np.linalg.norm(values[:, :10], axis=1) - 1.5*values[:, 10] - 2*values[:, 11]
    return keys, as_tensor(values), as_tensor(prior)


def candidate_waves(bank, channel, keys):
    waves = {j: single_wave(bank, channel, j) for j in dict.fromkeys(j for j, _ in keys)}
    return np.stack([waves[j][:, SWAP] if flip else waves[j] for j, flip in keys])


class SpatialNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.router = nn.Sequential(nn.Linear(ROUTES, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, 1))
        self.memory = nn.Sequential(nn.Linear(MEMORIES, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, 6))
        for head in (self.router, self.memory):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def route(self, values, prior):
        return torch.softmax(prior + 2 * torch.tanh(self.router(values).squeeze(-1)), dim=-1)

    def forward(self, additive, memory, gate):
        return additive * (1 + gate * torch.tanh(self.memory(memory)))


class SpatialROM:
    """Fitted, fixed-geometry response operator. Inputs and outputs are in kg/s and N."""
    def __init__(self, features, zones, donors, bank, network):
        self.features = np.asarray(features, dtype=float)
        self.zones = np.asarray(zones, dtype=int)
        self.donors = tuple(donors)
        self.bank = bank
        self.network = network

    def routes(self, jet, *, fixed=False):
        if jet in self.donors:
            return [(jet, 0)], np.ones(1)
        donors = [d for d in self.donors if d != jet]
        keys, values, prior = routing_inputs(self.features, self.zones, jet, donors)
        with torch.no_grad():
            weights = (prior.softmax(-1) if fixed else self.network.route(values, prior)).double().numpy()
        return keys, weights / weights.sum()

    def additive(self, u, *, fixed=False):
        u = np.asarray(u, dtype=float)
        if u.ndim != 2 or u.shape[1] != 24 or not len(u) or not np.isfinite(u).all():
            raise ValueError("输入必须为非空 T×24 有限有符号质量流量")
        base = np.zeros((len(u), 6))
        for idx in np.flatnonzero(u.any(axis=0)):
            keys, weights = self.routes(idx+1, fixed=fixed)
            waves = candidate_waves(self.bank, u[:, idx], keys)
            base += np.einsum("i,itc->tc", weights, waves)
        return base

    def predict(self, u):
        base = self.additive(u)
        memory, gate = interaction_inputs(np.asarray(u, dtype=float))
        with torch.no_grad():
            # Apply only the learned correction in float32; preserve original
            # CFD waveform precision wherever the gate closes.
            correction = np.tanh(self.network.memory(as_tensor(memory)).numpy())
        return base * (1 + gate * correction), base

    def save(self, path: Path):
        entries = []
        for (idx, sign), levels in self.bank.items():
            for level, (start, releases) in levels.items():
                entries.append(dict(idx=int(idx), sign=int(sign), level=float(level),
                                    start=torch.from_numpy(start), releases={k:torch.from_numpy(v) for k,v in releases.items()}))
        torch.save(dict(version=1, dt=SOLVER_DT, inputs=[f"J{j:02}" for j in range(1,25)], outputs=list(FORCES),
                        geometry=torch.from_numpy(self.features), zones=torch.from_numpy(self.zones), donors=list(self.donors),
                        entries=entries, network=self.network.state_dict()), path)

    @classmethod
    def load(cls, path: Path):
        packet = torch.load(path, weights_only=True, map_location="cpu")
        if (packet["version"] != 1 or packet["dt"] != SOLVER_DT or tuple(packet["outputs"]) != FORCES
                or packet["inputs"] != [f"J{j:02}" for j in range(1,25)]):
            raise ValueError("模型包与 24 口六区时间合同不符")
        bank = {}
        for row in packet["entries"]:
            levels = bank.setdefault((row["idx"],row["sign"]), {})
            levels[row["level"]] = (row["start"].numpy(), {k:v.numpy() for k,v in row["releases"].items()})
        net = SpatialNetwork()
        net.load_state_dict(packet["network"])
        return cls(packet["geometry"].numpy(),packet["zones"].numpy(),packet["donors"],bank,net.eval())


def _loss_weights(mask):
    idx = np.flatnonzero(mask & ((np.arange(len(mask)) + 1) % TRAIN_STRIDE == 0))
    if not len(idx):
        raise ValueError("训练掩码为空")
    late = idx >= len(mask)-1000
    w = np.full(len(idx), 1/len(idx))
    if late.any():
        w = .7*w + .3*late/late.sum()
    return idx, w


def _fit_router(rom, singles):
    matrices, geometry, priors = [], [], []
    for case in singles:
        jet, = participants(case)
        keys, g, prior = routing_inputs(rom.features, rom.zones, jet, [j for j in rom.donors if j != jet])
        waves = candidate_waves(rom.bank, case.commands[:, JETS.index(jet)], keys)
        idx, w = _loss_weights(case.mask)
        diff = (waves[:, idx] - case.delta[idx]) / 1000.
        # Quadratic waveform loss can be accumulated once before SGD. Time
        # weights include the native last 100 ms and equalize complete cases.
        errors = diff * np.sqrt(w[None, :, None] / 6)
        regional = errors.reshape(len(keys), -1)
        total = errors.sum(axis=2)
        matrices.append(as_tensor(.8*(regional @ regional.T) + .2*(total @ total.T)))
        geometry.append(g)
        priors.append(prior)
    grams, g, prior = torch.stack(matrices), torch.stack(geometry), torch.stack(priors)
    optimizer = torch.optim.Adam(rom.network.router.parameters(), lr=.02)
    history = []
    for _ in range(EPOCHS):
        weights = rom.network.route(g, prior)
        loss = torch.einsum("bi,bij,bj->b", weights, grams, weights).mean()
        loss = loss + .001*torch.mean(torch.square(weights-prior.softmax(-1)))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
    return history


def _fit_memory(rom, multi):
    additive, features, gates, targets, weights = [], [], [], [], []
    for case in multi:
        # Every active port in a calibration case has its own measured library.
        base = predict_library(rom.bank, case.commands)
        memory, gate = interaction_inputs(pack_commands(case.commands))
        idx, w = _loss_weights(case.mask)
        additive.append(base[idx] / 1000.)
        targets.append(case.delta[idx] / 1000.)
        features.append(memory[idx])
        gates.append(gate[idx])
        weights.append(w / len(multi))
    base, x, gate, target, w = [as_tensor(np.concatenate(a)) for a in (additive,features,gates,targets,weights)]
    optimizer = torch.optim.Adam(rom.network.memory.parameters(), lr=.015)
    history = []
    for _ in range(EPOCHS):
        predicted = rom.network(base, x, gate)
        error = predicted-target
        loss = (w * (.8*error.square().mean(dim=1) + .2*error.sum(dim=1).square()/6)).sum()
        loss = loss + .01*(w*(predicted-base).square().mean(dim=1)).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
    return history


def train(cases, features, zones, donors):
    if not all(participants(c).issubset(donors) for c in cases):
        raise ValueError("发现留出喷口参与拟合")
    singles = [c for c in cases if c.kind == "single"]
    multi = [c for c in cases if c.kind != "single"]
    if not singles or not multi:
        raise ValueError("空间与交互两个训练阶段都需要样本")
    torch.manual_seed(SEED)
    model = SpatialROM(features,zones,donors,response_bank(singles,donors),SpatialNetwork())
    history = dict(router=_fit_router(model,singles), memory=_fit_memory(model,multi))
    model.network.eval()
    return model, history

"""Geometry-conditioned deep residual operators for 24 signed commands and six lift histories."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from flow_control.rom import taskb_spatial24 as spatial, taskb_spatial_refine as local
from flow_control.rom.taskb_ssnn_data import FORCES, SOLVER_DT
from flow_control.rom.taskb_ssnn_memory import MODES, TIME_CONSTANTS, response_states

FORMAT = "taskb_deep_spatial_residual_v1"
VARIANTS = {"attention16": (16, True), "mlp64": (64, False), "attention64": (64, True)}
POLES = 1 + len(TIME_CONSTANTS) + 2 * len(MODES)
ZONE_FEATURES = 4 * POLES
LEGACY_VARIANTS = tuple(VARIANTS)
GRID_VARIANTS = ("modal_grid", "attention64_sample16", "attention64_grid", "mirror112_grid",
                 "attention112_grid", "mirror64_grid")
GRID_UPDATES = 320
UPDATES = 400
FORCE_SCALE = local.FORCE_SCALE
FLOW_SCALE = local.FLOW_SCALE


class MixingBlock(nn.Module):
    def __init__(self, width, attention):
        super().__init__()
        self.before_mix = nn.LayerNorm(width)
        self.before_mlp = nn.LayerNorm(width)
        self.attention = attention
        if attention:
            self.mixer = nn.MultiheadAttention(width, 4, batch_first=True)
        else:
            self.expand = nn.Linear(width, 2 * width)
            self.reduce = nn.Linear(2 * width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))

    def forward(self, tokens):
        x = self.before_mix(tokens)
        if self.attention:
            update, _ = self.mixer(x, x, x, need_weights=False)
        else:
            lifted = nn.functional.gelu(self.expand(x))
            update = self.reduce((lifted + lifted.mean(dim=1, keepdim=True)) * .5)
        tokens = tokens + update
        return tokens + self.mlp(self.before_mlp(tokens))


class ResidualHead(nn.Module):
    """Six spatial tokens exchange information with a seventh token carrying the base forecast."""
    def __init__(self, variant, *, hidden_width=None):
        super().__init__()
        width, attention = VARIANTS[variant]
        if hidden_width is not None:
            width = hidden_width
        self.zone_embedding = nn.Linear(ZONE_FEATURES, width)
        self.force_embedding = nn.Linear(18, width)
        self.position = nn.Parameter(torch.empty(7, width))
        nn.init.normal_(self.position, std=.08)
        self.blocks = nn.Sequential(*(MixingBlock(width, attention) for _ in range(2)))
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 6))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, zone, force, gate):
        tokens = torch.cat((self.zone_embedding(zone), self.force_embedding(force)[:, None]), dim=1)
        hidden = self.blocks(tokens + self.position)
        return 1.5 * gate * self.readout(hidden[:, -1]).tanh()


class ModalReadout(nn.Module):
    """Gated readout of fixed stable command modes and filtered base forces."""

    def __init__(self):
        super().__init__()
        self.readout = nn.Sequential(nn.Linear(6 * ZONE_FEATURES + 18, 6, bias=False))
        nn.init.zeros_(self.readout[-1].weight)

    def forward(self, zone, force, gate):
        modes = torch.cat((zone.flatten(1), force), dim=1)
        return gate * self.readout(modes)


class MirrorReadout(nn.Module):
    """A shared per-side decoder with ordered own/opposite inputs and station identity."""

    def __init__(self, width=112):
        super().__init__()
        self.embedding = nn.Linear(2 * (ZONE_FEATURES + 3), width)
        self.station = nn.Parameter(torch.empty(3, width))
        nn.init.normal_(self.station, std=.08)
        self.blocks = nn.Sequential(*(MixingBlock(width, attention=True) for _ in range(2)))
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)
        self.register_buffer("opposite", torch.tensor([1, 0, 3, 2, 5, 4]))

    def forward(self, zone, force, gate):
        force_by_zone = force.reshape(-1, 3, 6).transpose(1, 2)
        own = torch.cat((zone, force_by_zone), dim=-1)
        paired = torch.cat((own, own.index_select(1, self.opposite)), dim=-1)
        tokens = self.embedding(paired) + self.station.repeat_interleave(2, dim=0)
        return 1.5 * gate * self.readout(self.blocks(tokens)).squeeze(-1).tanh()


def make_head(variant):
    if variant == "modal_grid":
        return ModalReadout()
    if variant == "attention112_grid":
        return ResidualHead("attention64", hidden_width=112)
    if variant == "mirror64_grid":
        return MirrorReadout(width=64)
    if variant == "mirror112_grid":
        return MirrorReadout()
    if variant in ("attention64_grid", "attention64_sample16"):
        return ResidualHead("attention64")
    return ResidualHead(variant)


@dataclass
class Context:
    zone: np.ndarray
    force: np.ndarray
    gate: np.ndarray
    base: np.ndarray

    def at(self, idx):
        return [x[idx] for x in (self.zone, self.force, self.gate, self.base)]


def context(anchor, commands):
    """Single-sign branch. All command history, base filtering and gates use the native clock."""
    u = np.asarray(commands, dtype=float)
    if u.ndim != 2 or u.shape[1] != 24 or not len(u) or not np.isfinite(u).all():
        raise ValueError("动作须为非空、有限的 T×24 时序")
    if u.min() < 0 < u.max():
        raise ValueError("每个残差分支仅接收同号动作")
    base, _ = anchor.predict(u)
    force = np.column_stack((base, filtered_force(base, .005), filtered_force(base, .04))) / FORCE_SCALE
    zone = np.zeros((len(u), 6, POLES, 4), dtype=np.float32)
    unknown = []
    for col in np.flatnonzero(u.any(axis=0)):
        j = col + 1
        novel = j not in anchor.donors
        donor = anchor.neighbors[j][0] if novel else j
        y = abs(anchor.geometry[col, 1])
        dr = y - abs(anchor.geometry[donor - 1, 1])
        # Linear modal states commute with the spatial moments. The sign of each command is kept.
        history = response_states(u[:, col:col+1] / FLOW_SCALE, SOLVER_DT).reshape(len(u), POLES, 2)
        moments = np.array([1., y, anchor.geometry[col, 3], dr], dtype=np.float32)
        zone[:, anchor.zones[col]] += history[:, :, :1] * moments
        if novel:
            unknown.append(col)
    _, gate = spatial.interaction_inputs(u)
    if unknown:
        q = np.abs(u[:, unknown]).sum(axis=1, keepdims=True) / FLOW_SCALE
        gate = np.maximum(gate, np.tanh(q + 3 * spatial.one_pole(q, .12)))
    return Context(zone.reshape(len(u), 6, ZONE_FEATURES), force.astype(np.float32),
                   gate.astype(np.float32), base)


def filtered_force(values, tau):
    """Native first-order recurrence on a continuously varying force signal."""
    decay = np.exp(-SOLVER_DT * np.arange(1, 129) / tau)[:, None]
    injection = -np.expm1(-SOLVER_DT/tau)
    result = np.empty_like(values, dtype=float)
    state = np.zeros(values.shape[1])
    for lo in range(0, len(values), len(decay)):
        rows = values[lo:lo+len(decay)]
        powers = decay[:len(rows)]
        out = powers * (state + np.cumsum(injection * rows / powers, axis=0))
        result[lo:lo+len(rows)] = out
        state = out[-1]
    return result


class DeepSpatialROM:
    def __init__(self, anchor, variant, head=None):
        self.anchor = anchor
        self.variant = variant
        self.head = make_head(variant) if head is None else head

    def predict(self, commands):
        return predict_heads(self.anchor, {self.variant: self.head}, commands)[self.variant]


@torch.inference_mode()
def evaluate_head(head, zone, force, gate, base):
    pred = base.copy()
    live = np.flatnonzero(gate[:, 0] != 0)
    for lo in range(0, len(live), 512):
        idx = live[lo:lo+512]
        correction = head(*(torch.from_numpy(x[idx]) for x in (zone, force, gate)))
        pred[idx] += FORCE_SCALE * correction.double().numpy()
    return pred


def predict_heads(anchor, heads, commands):
    u = np.asarray(commands, dtype=float)
    if u.ndim != 2 or u.shape[1] != 24 or not len(u) or not np.isfinite(u).all():
        raise ValueError("动作须为非空、有限的 T×24 时序")
    branches = (np.maximum(u, 0), np.minimum(u, 0)) if u.min() < 0 < u.max() else (u,)
    result = {k: np.zeros((len(u), 6), dtype=float) for k in heads}
    for branch in branches:
        c = context(anchor, branch)
        for name, head in heads.items():
            result[name] += evaluate_head(head, c.zone, c.force, c.gate, c.base)
    return result


@dataclass
class FitRecord:
    case_id: str
    kind: str
    fields: list
    tail_start: int


def prepare(fit, ref, geometry, zones, donors):
    """Outer-fold base plus inner whole-port transfer examples. No held response enters either bank."""
    anchor, _ = local.train(fit, ref, geometry, zones, donors, seed=29)
    singles = [c for c in fit if c.kind == "single"]
    inner = {}
    for j in donors:
        others = [k for k in donors if k != j]
        if not any(zones[k-1] // 2 == zones[j-1] // 2 for k in others):
            continue
        eligible = [c for c in singles if j not in spatial.participants(c)]
        inner[j], _ = local.train(eligible, ref, geometry, zones, others, seed=29, single_only=True)
    records = []
    for case in fit:
        selected = anchor
        if case.kind == "single":
            j, = spatial.participants(case)
            if j not in inner:
                continue
            selected = inner[j]
        c = context(selected, spatial.pack_commands(case.commands))
        idx = local.valid_ticks(case)
        zone, force, gate, base = c.at(idx)
        if not np.any(gate):
            raise ValueError(f"训练工况缺少有效残差时段 {case.case_id}")
        fields = [zone, force, gate, base/FORCE_SCALE, case.delta[idx]/FORCE_SCALE, ref[idx]/FORCE_SCALE]
        records.append(FitRecord(case.case_id, case.kind, [f.astype(np.float32, copy=False) for f in fields],
                                 int(np.searchsorted(idx, len(case.mask)-1000))))
    return anchor, records


def stratified(rng, start, end, n):
    return start + ((np.arange(n) + rng.random(n)) * ((end-start)/n)).astype(int)


def train_grid_head(records, variant, seed):
    """Case-equal losses on all eligible 2 ms points, with a matched RMS ablation."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    stat_rng = np.random.default_rng(seed + 1)
    net = make_head(variant)
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=GRID_UPDATES, eta_min=.0001)
    history = []
    for step in range(GRID_UPDATES):
        batch = [records[i] for i in rng.integers(len(records), size=2)]
        lengths = [len(record.fields[0]) for record in batch]
        zone, force, gate, base, truth, ref = [
            torch.from_numpy(np.concatenate(column)) for column in zip(*(r.fields for r in batch))
        ]
        correction = net(zone, force, gate)
        pred = base + correction
        diff = pred - truth
        wave = .8 * diff.square().mean(-1) + .2 * diff.sum(-1).square() / 6
        pred_sum = (pred + ref).sum(-1)
        true_sum = (truth + ref).sum(-1)
        losses = []
        start = 0
        for record, n in zip(batch, lengths):
            end = start + n
            section = slice(start, end)
            indices = (start + stratified(stat_rng, 0, n, 16)
                       if variant == "attention64_sample16" else section)
            rms_error = pred_sum[indices].std(unbiased=False) - true_sum[indices].std(unbiased=False)
            mean_error = (pred_sum[section] - true_sum[section]).mean()
            losses.append(.65 * wave[section].mean() + .20 * wave[start + record.tail_start:end].mean()
                          + .075 * (mean_error.square() + rms_error.square())
                          + .01 * correction[section].square().mean())
            start = end
        loss = torch.stack(losses).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=2.)
        opt.step()
        schedule.step()
        if (step + 1) % 20 == 0:
            history.append(dict(update=step + 1, sampled_loss=float(loss.detach())))
    return net.eval(), history


def train_head(records, variant, seed):
    if variant in GRID_VARIANTS:
        return train_grid_head(records, variant, seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = ResidualHead(variant)
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=UPDATES, eta_min=.0001)
    history = []
    for step in range(UPDATES):
        batch = []
        for ix in rng.integers(len(records), size=6):
            record = records[ix]
            n = len(record.fields[0])
            ticks = np.r_[stratified(rng, 0, n, 16), stratified(rng, record.tail_start, n, 6)]
            batch.append([values[ticks] for values in record.fields])
        zone, force, gate, base, truth, ref = [torch.from_numpy(np.concatenate(col)) for col in zip(*batch)]
        correction = net(zone, force, gate)
        pred = base + correction
        diff = (pred-truth).view(6, 22, 6)
        wave = .8 * diff.square().mean(-1) + .2 * diff.sum(-1).square() / 6
        pred_total = (pred+ref).sum(-1).view(6,22)[:, :16]
        true_total = (truth+ref).sum(-1).view(6,22)[:, :16]
        stat = (pred_total.mean(-1)-true_total.mean(-1)).square()
        stat += (pred_total.std(-1, unbiased=False)-true_total.std(-1, unbiased=False)).square()
        loss = .65*wave[:, :16].mean() + .20*wave[:, 16:].mean() + .075*stat.mean() + .01*correction.square().mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=2.)
        opt.step()
        schedule.step()
        if (step+1) % 20 == 0:
            history.append(dict(update=step+1, sampled_loss=float(loss.detach())))
    return net.eval(), history


def save_head(path: Path, net, variant, anchor_hash):
    torch.save(dict(format=FORMAT, variant=variant, dt=SOLVER_DT, input_ids=list(range(1,25)), outputs=list(FORCES),
                    anchor_sha256=anchor_hash, weights=net.state_dict()), path)


def load_head(path: Path, anchor, anchor_hash):
    packet = torch.load(path, map_location="cpu", weights_only=True)
    if (packet["format"] != FORMAT or packet["anchor_sha256"] != anchor_hash or packet["dt"] != SOLVER_DT
            or packet["input_ids"] != list(range(1,25)) or tuple(packet["outputs"]) != FORCES):
        raise ValueError("深层权重与基础模型、时间或通道合同不匹配")
    model = DeepSpatialROM(anchor, packet["variant"])
    model.head.load_state_dict(packet["weights"])
    model.head.eval()
    return model

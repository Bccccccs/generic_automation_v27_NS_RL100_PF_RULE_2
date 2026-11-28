"""Native-step, sparse-history B56 for trajectories sharing the 0.6 s snapshot."""

from __future__ import annotations

import time
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from flow_control.rom.probabilistic_data import fit_scaler
from flow_control.rom.probabilistic_rom import ProbabilisticEnsembleROM
from flow_control.rom.taskb_ssnn import predict_flow

DT = 0.0001
INPUT_DELAYS = tuple(range(1990, -1, -10))
OUTPUT_DELAYS = tuple(range(91, 0, -10))
SEEDS = (42, 43, 44, 45, 46)
WIDTHS = (300, 300, 300)
HORIZON = 20
BATCH = 64
WINDOWS = 1024
WARMUP_EPOCHS = 4
REFRESH_EVERY = 4
LEARNING_RATE = 2.8e-4
WEIGHT_DECAY = 1e-4
CLIP = 1.0
ZERO = np.zeros((1, 6))


@dataclass
class Tracks:
    inputs: torch.Tensor
    target: torch.Tensor
    mask: torch.Tensor
    lengths: list[int]


def command_flow(u, flow):
    return predict_flow(u, np.asarray(flow["flow_retention"]), np.asarray(flow["flow_gain"]))


def training_scaler(cases, flows):
    return fit_scaler([SimpleNamespace(inputs=u[c.mask], outputs=c.delta[c.mask])
                       for u, c in zip(flows, cases, strict=True)])


def new_model(scaler, seeds=SEEDS):
    return ProbabilisticEnsembleROM(input_lags=len(INPUT_DELAYS), output_lags=len(OUTPUT_DELAYS),
                                    hidden_sizes=WIDTHS, member_seeds=seeds, scaler=scaler, dt_s=DT)


def tracks(model, flows, cases=None):
    """Left-pad each case with the standardized physical-zero input/output."""
    lengths = list(map(len, flows))
    n = max(lengths)
    u0, y0 = model.scaled(ZERO, ZERO)
    commands = np.broadcast_to(u0, (len(flows), n + INPUT_DELAYS[0], 6)).copy().astype(np.float32)
    targets = np.broadcast_to(y0, (len(flows), n, 6)).copy().astype(np.float32)
    masks = np.zeros((len(flows), n), dtype=bool)
    for i, u in enumerate(flows):
        case = cases[i] if cases is not None else None
        us, ys = model.scaled(u, case.delta if case is not None else ZERO)
        commands[i, INPUT_DELAYS[0]:INPUT_DELAYS[0] + len(u)] = us
        if case is not None:
            targets[i, :len(u)] = ys
            masks[i, :len(u)] = case.mask
    return Tracks(torch.from_numpy(commands), torch.from_numpy(targets), torch.from_numpy(masks), lengths)


def input_features(commands, cases, ticks):
    indices = ticks[..., None] + INPUT_DELAYS[0] - torch.tensor(INPUT_DELAYS)
    view = cases.reshape((len(cases),) + (1,) * (indices.ndim - 1))
    return commands[view, indices].flatten(-2)


def training_windows(train):
    pool = [(i, start) for i, n in enumerate(train.lengths)
            for start in range(0, n, HORIZON) if train.mask[i, start:start + HORIZON].any()]
    return np.asarray(pool, dtype=np.int64)


@torch.inference_mode()
def rollout(model, stream, *, members=None, limit=None, keep_spread=False):
    """Use one common mean feedback history at native steps, starting from physical zero."""
    members = tuple(model.members if members is None else members)
    n_cases = len(stream.lengths)
    steps = min(max(stream.lengths), limit) if limit is not None else max(stream.lengths)
    _, y0 = model.scaled(ZERO, ZERO)
    pad = OUTPUT_DELAYS[0]
    history = torch.zeros((n_cases, pad + steps, 6))
    history[:, :pad] = torch.tensor(y0, dtype=torch.float32)
    raw = torch.empty((len(members), n_cases, steps, 12)) if keep_spread else None
    output_taps = pad - torch.tensor(OUTPUT_DELAYS)
    n_inputs = len(INPUT_DELAYS) * 6
    tails = [m[1:] for m in members]
    weights_in = torch.cat([m[0].weight[:, :n_inputs] for m in members], dim=0)
    weights_out = torch.stack([m[0].weight[:, n_inputs:] for m in members])
    biases = torch.cat([m[0].bias for m in members])
    cases = torch.arange(n_cases)
    # The first linear layer separates command and recurrent contributions exactly.
    # Chunking caps temporary storage independently of trajectory length.
    for start in range(0, steps, 128):
        ticks = torch.arange(start, min(start + 128, steps))
        u = input_features(stream.inputs, cases, ticks.expand(n_cases, -1))
        parts = F.linear(u, weights_in, biases).reshape(n_cases, len(ticks), len(members), -1)
        parts = parts.permute(1, 2, 0, 3).contiguous()
        for local, command_part in enumerate(parts):
            k = start + local
            past = history[:, k + output_taps].flatten(1)
            hidden = command_part + torch.bmm(past.expand(len(members), -1, -1), weights_out.transpose(1, 2))
            heads = torch.stack([tail(hidden[j]) for j, tail in enumerate(tails)])
            history[:, pad + k] = heads[..., :6].mean(0)
            if raw is not None:
                raw[:, :, k] = heads
    means = history[:, pad:]
    if not torch.isfinite(means).all() or means.abs().max() > 1e12:
        raise ValueError("B56 自由滚动出现发散")
    if raw is None:
        return means
    mu, log_variance = model._distribution_heads(raw, None)
    if not torch.isfinite(log_variance).all():
        raise ValueError("B56 方差输出非有限")
    return means, mu, log_variance.exp()


def physical_distribution(model, prediction):
    normalized_mean, member_means, member_vars = (array.numpy().astype(np.float64) for array in prediction)
    scale = np.asarray(model.scaler["output_scale"])
    offset = np.asarray(model.scaler["output_mean"])
    mean = normalized_mean * scale + offset
    member_means = member_means * scale + offset
    member_vars *= scale**2
    aleatoric = member_vars.mean(axis=0)
    epistemic = member_means.var(axis=0)
    return {"mean": mean, "aleatoric_var": aleatoric, "epistemic_var": epistemic,
            "total_var": aleatoric + epistemic, "member_means": member_means, "member_vars": member_vars}


def optimization_epoch(model, member, optimizer, train, pool, selection, rng, *, context=None):
    """With context, unroll HORIZON predictions through the recurrent taps and apply target masks."""
    nll_sum = 0.0
    points = 0
    y0 = torch.tensor(model.scaled(ZERO, ZERO)[1], dtype=torch.float32)
    pad = OUTPUT_DELAYS[0]
    n_inputs = len(INPUT_DELAYS) * 6
    first, tail = member[0], member[1:]
    timer = time.perf_counter()
    order = rng.permutation(selection)
    for left in range(0, len(order), BATCH):
        batch = torch.as_tensor(pool[order[left:left + BATCH]])
        cases, starts = batch.unbind(1)
        if context is None:
            # Isolated warm-up target with a zero output history. Sampling inside
            # a native block is random but uses its physical command prefix.
            starts = starts + torch.from_numpy(rng.integers(HORIZON, size=len(starts)))
            use = train.mask[cases, starts]
            if not use.any():
                continue
            cases, starts = cases[use], starts[use]
            targets = train.target[cases, starts][:, None]
            valid = train.mask[cases, starts][:, None]
            commands = input_features(train.inputs, cases, starts)[:, None]
            past = y0.expand(len(cases), len(OUTPUT_DELAYS), 6).flatten(1)
            mean, logvar = model.forward(member, torch.cat((commands[:, 0], past), dim=1))
            mean, logvar = mean[:, None], logvar[:, None]
        else:
            ticks = starts[:, None] + torch.arange(HORIZON)
            targets, valid = train.target[cases[:, None], ticks], train.mask[cases[:, None], ticks]
            commands = input_features(train.inputs, cases, ticks)
            prefix = context[cases[:, None], starts[:, None] + torch.arange(pad)]
            past_rows = list(prefix.unbind(dim=1))
            command_parts = F.linear(commands, first.weight[:, :n_inputs], first.bias).unbind(1)
            heads = []
            for k, command_part in enumerate(command_parts):
                past = torch.cat([past_rows[pad + k - lag] for lag in OUTPUT_DELAYS], dim=1)
                result = tail(command_part + F.linear(past, first.weight[:, n_inputs:]))
                heads.append(result)
                past_rows.append(result[:, :6])
            mean, logvar = model._distribution_heads(torch.stack(heads, dim=1), None)
        count = int(valid.sum())
        loss = 0.5 * (logvar[valid] + (targets[valid] - mean[valid]).square() * (-logvar[valid]).exp()).mean()
        if not torch.isfinite(loss):
            raise ValueError("B56 训练损失非有限")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(member.parameters(), CLIP, error_if_nonfinite=True)
        optimizer.step()
        nll_sum += float(loss.detach()) * count
        points += count
    return {"nll": nll_sum / points, "scored_steps": points,
            "last_gradient_norm": float(grad), "optimizer_seconds": time.perf_counter() - timer}


def optimizer_for(member):
    return torch.optim.Adam(member.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)


def padded_context(model, predicted):
    y0 = torch.tensor(model.scaled(ZERO, ZERO)[1], dtype=torch.float32)
    return torch.cat((y0.expand(len(predicted), OUTPUT_DELAYS[0], 6), predicted), dim=1)


def masked_rmse(model, normalized, cases):
    scale = np.asarray(model.scaler["output_scale"])
    offset = np.asarray(model.scaler["output_mean"])
    return float(np.mean([np.sqrt(np.mean((p[:len(c.mask)][c.mask] * scale + offset
                                          - c.delta[c.mask])**2, axis=0)).mean()
                          for p, c in zip(normalized.numpy(), cases, strict=True)]))

"""Command-driven Gaussian residuals with bounded shared damped modes."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from flow_control.rom.taskb_ssnn import low_pass
from flow_control.rom.taskb_ssnn_data import SOLVER_DT as DT

ARMS = {"colored_adaptive": (3, True, True), "colored_constant": (3, True, False),
        "instant_correlated": (3, False, True), "one_factor": (1, True, True)}
LAGS = (10, 100, 250, 500)
STRIDE = 10
SEEDS = (17, 29)
PARTICLES = 160
PARTICLE_SEED = 61118
TAU_MIN, TAU_MAX = 0.002, 0.5
FREQ_MIN, FREQ_MAX = 2.0, 120.0


def features(flow):
    """All rows depend only on the same and preceding commanded intervals."""
    action = np.asarray(flow, dtype=float) / 1.43
    u = np.column_stack((action, np.abs(action)))
    tau = np.asarray([0.005, 0.05, 0.2])
    memories = low_pass(np.repeat(u[:, None, :], len(tau), axis=1), np.exp(-DT / tau[:, None]))
    active = np.maximum.accumulate(np.any(u != 0, axis=1))
    envelope = np.abs(action).sum(1) + memories[:, -1, 6:].sum(1)
    gate = np.where(active, 0.25 + 0.75 * np.tanh(envelope), 0.0)
    return np.column_stack((u, memories.reshape(len(u), -1))).astype(np.float32), gate.astype(np.float32)


def bounded_logit(value, lo, hi):
    ratio = (torch.tensor(value) - lo) / (hi - lo)
    return torch.logit(ratio)


class ResidualHead(nn.Module):
    def __init__(self, arm, n_features=48):
        super().__init__()
        self.arm = arm
        self.factors, self.memory, self.adaptive = ARMS[arm]
        m = self.factors
        self.loading = nn.Parameter(torch.empty(6, m).normal_(std=0.25))
        self.local = nn.Parameter(torch.full((6,), -0.45))
        if self.memory:
            self.tau_logit = nn.Parameter(bounded_logit([0.11, 0.07, 0.035][:m], TAU_MIN, TAU_MAX))
            if m > 1:
                self.hz_logit = nn.Parameter(bounded_logit([7.0, 32.0][:m - 1], FREQ_MIN, FREQ_MAX))
        if self.adaptive:
            self.network = nn.Sequential(nn.Linear(n_features, 12), nn.Tanh(), nn.Linear(12, m + 6))
            nn.init.zeros_(self.network[-1].weight)
            nn.init.zeros_(self.network[-1].bias)

    def poles(self):
        if not self.memory:
            return self.local.new_zeros(self.factors), self.local.new_zeros(self.factors)
        tau = TAU_MIN + (TAU_MAX - TAU_MIN) * self.tau_logit.sigmoid()
        zero = self.local.new_zeros(1)
        frequency = (torch.cat((zero, FREQ_MIN + (FREQ_MAX - FREQ_MIN) * self.hz_logit.sigmoid()))
                     if self.factors > 1 else zero)
        return torch.exp(-DT / tau), 2 * math.pi * DT * frequency

    def innovation(self, x, gate):
        if self.adaptive:
            scale = (1.25 * self.network(x).tanh()).exp()
        else:
            scale = x.new_ones(x.shape[:-1] + (self.factors + 6,))
        latent = gate[..., None] * scale[..., :self.factors]
        local = gate[..., None] * (0.08 + torch.nn.functional.softplus(self.local)) * scale[..., self.factors:]
        return latent.square(), local.square()

    def moments(self, x, gate):
        latent, local = self.innovation(x, gate)
        rho, phase = self.poles()
        if self.memory:
            n = x.shape[1]
            power = rho.square()
            ticks = torch.arange(n, dtype=x.dtype, device=x.device)
            impulse = (1 - power) * torch.pow(power, ticks[:, None])
            size = 1 << (2 * n - 1).bit_length()
            kernel = torch.fft.rfft(impulse, n=size, dim=0)
            latent = torch.fft.irfft(torch.fft.rfft(latent, n=size, dim=1) * kernel, n=size, dim=1)[:, :n]
            latent = latent.clamp(min=0) * (gate[..., None] > 0)
        return latent, local, rho, phase, self.loading


def covariance(latent, local, loading):
    return (loading * latent[..., None, :]) @ loading.T + torch.diag_embed(local)


def normal_nll(residual, cov):
    """Six-variate Gaussian log score, per channel, in normalized units."""
    eye = torch.eye(6, dtype=cov.dtype, device=cov.device)
    chol = torch.linalg.cholesky(cov + 1e-5 * eye)
    white = torch.linalg.solve_triangular(chol, residual[..., None], upper=False)
    return (white.square().sum((-2, -1)) + 2 * chol.diagonal(dim1=-1, dim2=-2).log().sum(-1)
            + 6 * math.log(2 * math.pi)) / 12


def objective(moment, residual, mask, gate):
    latent, local, rho, phase, loading = moment
    valid = mask & (gate > 0)
    idx = torch.arange(STRIDE - 1, residual.shape[1], STRIDE)
    a = valid[:, idx]
    point = normal_nll(residual[:, idx][a], covariance(latent[:, idx][a], local[:, idx][a], loading)).mean()
    increments = []
    for lag in LAGS:
        now = idx[idx >= lag]
        back = now - lag
        keep = valid[:, now] & valid[:, back]
        if not keep.any():
            continue
        p, old = latent[:, now][keep], latent[:, back][keep]
        correlation = rho.pow(lag) * (phase * lag).cos()
        difference = (p + old - 2 * correlation * old).clamp(min=0)
        variance = covariance(difference, local[:, now][keep] + local[:, back][keep], loading)
        increments.append(normal_nll((residual[:, now] - residual[:, back])[keep], variance).mean())
    if not increments:
        raise ValueError("No valid residual lag pairs")
    lag = torch.stack(increments).mean()
    return (point + lag) / 2, point, lag


def white_sigma(residual, gate, mask):
    keep = (gate > 0) & mask
    sigma = residual[keep] / gate[keep][:, None]
    return sigma.square().mean(0).sqrt().clamp(min=0.08)


def white_moments(gate, sigma):
    zeros = gate.new_zeros((*gate.shape, 0))
    return zeros, (gate[..., None] * sigma).square(), gate.new_zeros(0), gate.new_zeros(0), gate.new_zeros((6, 0))


@torch.inference_mode()
def draw(head, sigma, x, gate, seed=PARTICLE_SEED, particles=PARTICLES):
    """Use common innovation streams indexed by particle and native step."""
    n = len(gate)
    local_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    local_noise = local_rng.standard_normal((n, particles, 6), dtype=np.float32)
    if head is None:
        scale = gate[:, None] * sigma[None]
        return (local_noise * scale[:, None]).transpose(1, 0, 2)
    q, local = head.innovation(torch.from_numpy(x)[None], torch.from_numpy(gate)[None])
    rho, phase = (a.numpy() for a in head.poles())
    q, local = q[0].numpy(), local[0].numpy()
    innovation = np.sqrt(q * (1 - rho**2))
    shared = np.random.default_rng(np.random.SeedSequence([seed, 0]))
    noise = shared.standard_normal((n, particles, 3, 2), dtype=np.float32)[:, :, :head.factors]
    state = np.zeros((particles, head.factors, 2), dtype=np.float32)
    c, s = rho * np.cos(phase), rho * np.sin(phase)
    result = local_noise * np.sqrt(local)[:, None]
    loading = head.loading.detach().numpy().T
    for i, eps in enumerate(noise):
        real = state[..., 0] * c - state[..., 1] * s
        imag = state[..., 0] * s + state[..., 1] * c
        state[..., 0] = real + innovation[i] * eps[..., 0]
        state[..., 1] = imag + innovation[i] * eps[..., 1]
        result[i] += state[..., 0] @ loading
    return result.transpose(1, 0, 2)

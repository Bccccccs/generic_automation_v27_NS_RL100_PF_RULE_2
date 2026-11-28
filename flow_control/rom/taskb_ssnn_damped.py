"""Bounded, differentiable response poles on the existing Task B memory SS-NN."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from flow_control.rom.taskb_ssnn_memory import MODES, TIME_CONSTANTS, MemorySSNN

FREQ_LOW, FREQ_HIGH = 1 / 0.3, 120.0


@dataclass
class CommandSegments:
    forcing: torch.Tensor
    edges: np.ndarray

    @classmethod
    def from_commands(cls, commands):
        values = np.asarray(commands, dtype=np.float32)
        edges = np.r_[0, np.flatnonzero(np.any(np.diff(values, axis=0), axis=1)) + 1, len(values)]
        return cls(torch.from_numpy(np.column_stack((values[edges[:-1]], np.abs(values[edges[:-1]])))), edges)


class DampedMemorySSNN(MemorySSNN):
    """Real decays and conjugate oscillators with independent regional readout."""

    def __init__(self, size, dt_ratio, width):
        super().__init__(size, dt_ratio, width)
        self.tau_adjustment = nn.Parameter(torch.zeros(len(TIME_CONSTANTS) + len(MODES)))
        self.frequency_adjustment = nn.Parameter(torch.zeros(len(MODES)))
        self.register_buffer("initial_tau", torch.tensor((*TIME_CONSTANTS, *(tau for _, tau in MODES))),
                             persistent=False)
        frequencies = torch.tensor([hz for hz, _ in MODES])
        self.register_buffer("initial_frequency_logit",
                             torch.logit((frequencies - FREQ_LOW) / (FREQ_HIGH - FREQ_LOW)), persistent=False)

    def pole_values(self):
        tau = self.initial_tau * (math.log(4) * self.tau_adjustment.tanh()).exp()
        hz = FREQ_LOW + (FREQ_HIGH - FREQ_LOW) * (self.initial_frequency_logit + self.frequency_adjustment).sigmoid()
        return tau, hz

    def rates(self):
        tau, hz = self.pole_values()
        imaginary = torch.cat((torch.zeros_like(tau[:len(TIME_CONSTANTS)]), 2 * math.pi * hz))
        return torch.complex(-tau.reciprocal(), imaginary)

    def features(self, segments, ticks=None, *, rates=None):
        if ticks is None:
            ticks = np.arange(segments.edges[-1])
        rates = self.rates() if rates is None else rates
        state = rates.new_zeros((len(rates), segments.forcing.shape[1]))
        parts = []
        boundaries = np.searchsorted(ticks, segments.edges)
        offsets = torch.from_numpy(ticks).to(dtype=rates.real.dtype, device=rates.device)
        for index, (start, end) in enumerate(zip(segments.edges[:-1], segments.edges[1:], strict=True)):
            forcing = segments.forcing[index]
            difference = state - forcing
            a, b = boundaries[index:index + 2]
            if b > a:
                seconds = (offsets[a:b] - int(start) + 1) * self.dt
                z = forcing + (seconds[:, None] * rates).exp()[:, :, None] * difference
                parts.append(torch.cat((forcing.expand(b - a, -1), z.real.flatten(1),
                                        z[:, len(TIME_CONSTANTS):].imag.flatten(1)), dim=1))
            if index + 1 < len(segments.forcing):
                state = forcing + ((int(end) - int(start)) * self.dt * rates).exp()[:, None] * difference
        return torch.cat(parts)

    def rollout(self, commands):
        base, hidden = self.base.rollout(commands)
        rates = self.rates()
        features = torch.stack([self.features(CommandSegments.from_commands(x.detach().cpu().numpy()), rates=rates)
                                for x in commands])
        return base + self.correction(features), hidden

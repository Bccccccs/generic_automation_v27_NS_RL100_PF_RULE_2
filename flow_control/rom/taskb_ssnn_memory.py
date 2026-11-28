"""Causal fixed-pole response states and a learned correction to a frozen SS-NN."""

import numpy as np
import torch
from torch import nn

from flow_control.rom.taskb_ssnn import StateSpaceNN

TIME_CONSTANTS = (0.001, 0.005, 0.02, 0.08, 0.25)
# Damped oscillatory modes (Hz, decay time in seconds).
MODES = ((4, 0.24), (12, 0.13), (35, 0.06), (100, 0.02))


def response_states(commands, dt):
    """Compute z[k] = p*z[k-1]+(1-p)*u[k] on constant-command intervals."""
    rate = np.array([-1 / tau for tau in TIME_CONSTANTS] +
                    [-1 / tau + 2j * np.pi * freq for freq, tau in MODES])
    forcing = np.column_stack((commands, np.abs(commands)))
    edges = np.r_[0, np.flatnonzero(np.any(np.diff(forcing, axis=0), axis=1)) + 1, len(forcing)]
    state = np.zeros((len(rate), forcing.shape[1]), dtype=complex)
    width = forcing.shape[1] * (1 + len(rate) + len(MODES))
    result = np.empty((len(forcing), width), dtype=np.float32)
    for lo, hi in zip(edges[:-1], edges[1:]):
        times = np.arange(1, hi-lo+1) * dt
        decay = np.exp(times[:, None] * rate)
        history = forcing[lo] + (state - forcing[lo]) * decay[:, :, None]
        result[lo:hi] = np.column_stack((forcing[lo:hi], history.real.reshape(hi-lo, -1),
                                         history[:, len(TIME_CONSTANTS):].imag.reshape(hi-lo, -1)))
        state = history[-1]
    return result


class MemorySSNN(nn.Module):
    def __init__(self, size, dt_ratio, width):
        super().__init__()
        self.base = StateSpaceNN(size, dt_ratio)
        self.dt = dt_ratio * 0.001
        dimension = 12 * (1 + len(TIME_CONSTANTS) + 2 * len(MODES))
        self.hidden = nn.Linear(dimension, width)
        self.readout = nn.Linear(width, 6, bias=False)
        nn.init.zeros_(self.readout.weight)

    def correction(self, states):
        return self.readout(self.hidden(states).tanh() - self.hidden.bias.tanh())

    def rollout(self, commands):
        base, hidden = self.base.rollout(commands)
        features = np.stack([response_states(x.detach().cpu().numpy(), self.dt) for x in commands])
        return base + self.correction(torch.as_tensor(features, device=commands.device)), hidden

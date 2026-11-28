"""Signed, geometry-conditioned interaction corrections for two rectangular jet pulses."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from flow_control.rom.taskb_ssnn_memory import response_states
from flow_control.rom.taskb_ssnn_data import SOLVER_DT


@dataclass
class PairInput:
    additive: np.ndarray
    edge: np.ndarray
    gate: np.ndarray
    descriptor: np.ndarray


def encode(anchor, commands):
    u = np.asarray(commands, dtype=float)
    if u.ndim != 2 or u.shape[1] != 24 or not len(u) or not np.isfinite(u).all():
        raise ValueError("需要有限的 T×24 动作")
    ports = np.flatnonzero(u.any(0))
    if len(ports) > 2:
        raise ValueError("模型支持至多两个各执行一次矩形脉冲的喷口")
    nodes, weights, starts, durations, levels, waves, positions = [], [], [], [], [], [], []
    for j in ports:
        times = np.flatnonzero(u[:, j])
        q = u[times[0], j]
        if len(times) != times[-1]-times[0]+1 or not np.all(u[times, j] == q):
            raise ValueError("每个喷口只支持一个固定流量的连续脉冲")
        isolated = np.zeros_like(u)
        isolated[:, j] = u[:, j]
        wave = anchor.components(isolated)[0]
        state = response_states(u[:, j:j+1]/1.43, SOLVER_DT)
        # Geometry uses the train-body frame, slot area and face normal.
        pos = anchor.geometry[j, [0,1,2,6,7,8,9]]
        nodes.append(np.column_stack((np.broadcast_to(pos,(len(u),len(pos))),state[:,::2],wave/1000)))
        weights.append(np.minimum(1., abs(state[:,0])+4*state[:,11]))
        starts.append(times[0])
        durations.append(len(times)*SOLVER_DT)
        levels.append(q/1.43)
        waves.append(wave)
        positions.append(pos)
    additive = sum(waves, np.zeros((len(u),6)))
    if len(ports) != 2:
        return PairInput(additive, None, None, None)
    order = np.lexsort((ports, starts))
    a,b = order
    dx,dy = positions[b][:2] - positions[a][:2]
    lag = (starts[b]-starts[a])*SOLVER_DT
    # Whole-schedule descriptors are exclusive to the scalar, offline ranking head.
    desc = [abs(dx), abs(dy), np.sign(positions[a][1]*positions[b][1]), np.mean(levels),
            abs(levels[a]-levels[b]), np.prod(levels), sum(durations)/.2, lag/.15,
            np.sign(lag)*dx, np.sign(lag)*(levels[a]-levels[b]), starts[a]*SOLVER_DT/.1]
    return PairInput(additive, np.stack(nodes,axis=1).astype('float32'),
                     (weights[0]*weights[1])[:,None].astype('float32'), np.asarray(desc))


class InteractionNet(nn.Module):
    """A shared directed edge function, summed over both target-source orderings."""
    def __init__(self, node_size):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(2*node_size,40),nn.SiLU(),nn.Linear(40,40),
                                    nn.SiLU(),nn.Linear(40,6))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, nodes, gate):
        first, second = nodes.unbind(dim=-2)
        ab = self.layers(torch.cat((first,second),dim=-1))
        ba = self.layers(torch.cat((second,first),dim=-1))
        return gate * torch.tanh((ab+ba)/2)


def rms_change(delta, off):
    return (delta+off).sum(1).std() - off.sum(1).std()


def descriptor(encoded, off):
    # Nondimensional predicted effect and spatially resolved variation of the additive response.
    return np.r_[encoded.descriptor, rms_change(encoded.additive,off)/500,
                 encoded.additive.std(axis=0)/1000]


def kernel(a,b):
    dist=((a[:,None,:]-b[None,:,:])**2).sum(-1)
    return np.exp(-dist/6)


class ResidualGP:
    """Fixed RBF covariance with a nugget. Predicts full-window RMS discrepancy in N."""
    def __init__(self, x, alpha):
        self.x, self.alpha = x,alpha

    @classmethod
    def fit(cls, x, residual):
        covariance = kernel(x,x) + .15*np.eye(len(x))
        return cls(x,np.linalg.solve(covariance,residual))

    def predict(self,x):
        return kernel(np.atleast_2d(x), self.x) @ self.alpha

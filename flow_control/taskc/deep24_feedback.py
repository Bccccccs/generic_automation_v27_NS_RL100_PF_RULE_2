"""Two sequential jet decisions with observed force history and a frozen 24-port ROM."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import torch
from torch import nn

from flow_control.rom import taskb_deep24 as deep, taskb_spatial24 as spatial
from flow_control.taskc.v3_rms import STEPS, catalog, command_path

HISTORY = 1000  # 100 ms at the native interval
BIN = 100  # average the six loads over each 10 ms bin
N_ACTIONS = len(catalog()[1])
N_PAIRS = N_ACTIONS ** 2
LEGACY = (12, 2, 7, 2)  # J19 blow, J02 blow, J11 suction, J02 blow
HEAD = "attention64"


def binned(history):
    return history.reshape(HISTORY // BIN, BIN, 6).mean(axis=1).ravel()


@dataclass
class Responses:
    # Sum of the six delta loads on all native ticks, including the 300 ms recovery.
    total: np.ndarray
    # Six loads over the first 100 ms, compressed only for the policy observation.
    first: np.ndarray


def response_bank(anchor, heads):
    names = [HEAD, "local"]
    totals = {k: np.empty((N_PAIRS + 1, STEPS)) for k in names}
    first = {k: np.empty((N_ACTIONS, HISTORY, 6)) for k in names}
    sequences = [(a, a, b, b) for a, b in product(range(N_ACTIONS), repeat=2)]
    max_error = 0.
    for i, seq in enumerate([*sequences, LEGACY]):
        commands = spatial.pack_commands(command_path(seq))
        curves = deep.predict_heads(anchor, heads, commands)
        curves["local"] = anchor.predict(commands)[0]
        for name in names:
            curve = curves[name]
            if not np.isfinite(curve).all():
                raise ValueError("代理力包含非有限值")
            totals[name][i] = curve.sum(axis=1)
            if i == 0:
                np.testing.assert_array_equal(curve, 0.)
            if i >= N_PAIRS:
                continue
            a, b = seq[0], seq[2]
            if b == 0:
                first[name][a] = curve[:HISTORY]
            error = np.max(abs(curve[:HISTORY] - first[name][a]))
            max_error = max(max_error, float(error))
    if max_error > .002:
        raise ValueError(f"第二个决策影响前缀，最大差 {max_error} N")
    return {k: Responses(totals[k], np.stack([binned(x) for x in first[k]])) for k in names}, max_error


@dataclass
class Backgrounds:
    before: np.ndarray  # last 100 ms before onset, six measured loads
    during: np.ndarray  # first 100 ms after onset, all-off loads
    total: np.ndarray  # all-off total over the entire episode

    @classmethod
    def from_windows(cls, windows):
        before, during, total = [], [], []
        for wave in windows:
            if wave.shape != (HISTORY + STEPS, 6) or not np.isfinite(wave).all():
                raise ValueError("背景需含 100 ms 历史与 500 ms 评估段的六区力")
            before.append(binned(wave[:HISTORY]))
            during.append(binned(wave[HISTORY:2*HISTORY]))
            total.append(wave[HISTORY:].sum(axis=1))
        return cls(np.stack(before), np.stack(during), np.stack(total))


def random_phases(spectrum, n, rng):
    # The same phase at each frequency preserves the six-channel cross spectrum.
    phase = np.exp(2j * np.pi * rng.random(len(spectrum)))
    phase[0] = 1.
    if n % 2 == 0:
        phase[-1] = rng.choice([-1., 1.])
    return np.fft.irfft(spectrum * phase[:, None], n=n, axis=0)


def noise_bank(training_trace, seed, count):
    rng = np.random.default_rng(seed)
    n = len(training_trace)
    spectrum = np.fft.rfft(training_trace, axis=0)
    def windows():
        for _ in range(count):
            wave = random_phases(spectrum, n, rng)
            begin = rng.integers(n - HISTORY - STEPS + 1)
            yield wave[begin:begin + HISTORY + STEPS]
    return Backgrounds.from_windows(windows())


def gains(off, delta):
    """Every entry equals 100 * (1 - std(off + delta) / std(off)) on native ticks."""
    x = off - off.mean(axis=1, keepdims=True)
    d = delta - delta.mean(axis=1, keepdims=True)
    v = np.mean(x*x, axis=1, keepdims=True)
    if np.any(v <= 0):
        raise ValueError("全关背景的去均值 RMS 必须为正")
    combined = v + np.mean(d*d, axis=1) + (2. / x.shape[1]) * (x @ d.T)
    return 100. * (1. - np.sqrt(np.maximum(combined, 0.) / v))


class Policy(nn.Module):
    def __init__(self, center, scale):
        super().__init__()
        features = HISTORY // BIN * 6
        self.register_buffer("center", torch.as_tensor(center, dtype=torch.float32).repeat(features // 6))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32).repeat(features // 6))
        self.first = nn.Sequential(nn.Linear(features, 64), nn.Tanh(), nn.Linear(64, N_ACTIONS))
        self.second = nn.Sequential(nn.Linear(2*features + N_ACTIONS, 64), nn.Tanh(), nn.Linear(64, N_ACTIONS))
        for branch in (self.first, self.second):
            nn.init.zeros_(branch[-1].weight)
            nn.init.zeros_(branch[-1].bias)

    def logits(self, before, during=None, action=None):
        past = (before - self.center) / self.scale
        if during is None:
            return self.first(past)
        observed = (during - self.center) / self.scale
        previous = nn.functional.one_hot(action, N_ACTIONS).to(observed)
        return self.second(torch.cat([past, observed, previous], dim=1))


def tensor(values):
    return torch.as_tensor(values, dtype=torch.float32)


def act(policy, before, during, first_delta, *, sample, feedback=True):
    def decision(logits):
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample() if sample else logits.argmax(1)
        return action, dist.log_prob(action), dist.entropy()
    a, log_a, ent_a = decision(policy.logits(before))
    latest = during + first_delta[a] if feedback else before
    b, log_b, ent_b = decision(policy.logits(before, latest, a))
    return a * N_ACTIONS + b, log_a + log_b, ent_a + ent_b


def train(seed, background, response, rewards, center, scale, *, feedback=True, updates=800, batch_size=96):
    torch.manual_seed(seed)
    policy = Policy(center, scale)
    opt = torch.optim.Adam(policy.parameters(), lr=.0015)
    before, during, delta, reward = map(tensor, (background.before, background.during, response.first, rewards))
    trace = []
    # REINFORCE only consumes the reward of the sampled pair. The legacy row and the
    # exhaustive fixed/oracle comparisons are never used as training targets.
    baseline = 0.
    for step in range(updates):
        idx = torch.randint(len(before), (batch_size,))
        seq, log_prob, entropy = act(policy, before[idx], during[idx], delta, sample=True, feedback=feedback)
        score = reward[idx, seq]
        loss = -((score - baseline) * log_prob + .05 * entropy).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.)
        opt.step()
        baseline = .95 * baseline + .05 * score.mean().item()
        if step == 0 or (step + 1) % 20 == 0:
            trace.append(dict(update=step+1, mean_sample_gain_pct=score.mean().item(),
                              mean_joint_entropy=entropy.mean().item()))
    return policy.eval(), trace


@torch.inference_mode()
def rollout(policy, background, response, permutation=None, *, feedback=True):
    # Shuffling reassigns whole exogenous observation histories across runs while
    # retaining the response of the action actually taken by the policy.
    order = np.arange(len(background.before)) if permutation is None else permutation
    chosen, _, _ = act(policy, tensor(background.before[order]), tensor(background.during[order]),
                       tensor(response.first), sample=False, feedback=feedback)
    return chosen.numpy()

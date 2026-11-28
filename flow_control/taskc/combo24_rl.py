"""Batched two-decision REINFORCE with a group-balanced exploration distribution."""
from contextlib import nullcontext
import hashlib

import numpy as np


HIDDEN = 64
LEARNING_RATE = .002
EXPLORE = .08
NEWTON_SCALE = 1000.0
GROUPS = ("off", "single", "same", "mixed")


def group_prior(groups):
    names = np.asarray(groups)
    if names.ndim != 1 or set(names.tolist()) != set(GROUPS) or np.sum(names == "off") != 1:
        raise ValueError("动作须包含一个全关以及单口、同号和异号三类非空动作")
    prior = np.empty(len(names), dtype=np.float32)
    for name in GROUPS:
        mask = names == name
        prior[mask] = 1. / (len(GROUPS) * mask.sum())
    return prior


def _backend(device):
    if device == "cpu":
        return np, nullcontext()
    import cupy as cp
    return cp, cp.cuda.Device(int(device))


def _host(xp, array):
    return np.asarray(array) if xp is np else xp.asnumpy(array)


def _samples(seed, count, updates, batch_size):
    if min(count, updates, batch_size) < 1:
        raise ValueError("背景数、更新数及每批回合数必须为正")
    # Each policy and the fixed random-search comparator see the same environment draws.
    scenes = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    noise = np.random.default_rng(np.random.SeedSequence([seed, 2]))
    for _ in range(updates):
        yield scenes.integers(count, size=batch_size, dtype=np.int64), noise.random((2,batch_size))


def _init(seed, n_features, n_actions):
    rng = np.random.default_rng(seed)
    weights = {}
    for stage, size in (("first", n_features), ("second", 2*n_features+n_actions)):
        weights[stage+"_in"] = rng.normal(0., size**-.5, (size, HIDDEN)).astype(np.float32)
        weights[stage+"_in_bias"] = np.zeros(HIDDEN, dtype=np.float32)
        weights[stage+"_out"] = np.zeros((HIDDEN,n_actions), dtype=np.float32)
        weights[stage+"_out_bias"] = np.zeros(n_actions, dtype=np.float32)
    return weights


def _scale_vector(values, width):
    vector = np.asarray(values, dtype=np.float32)
    if vector.ndim != 1 or len(vector) not in (6, width) or width % len(vector):
        raise ValueError("观测标准化参数的长度应等于六区数或整段历史宽度")
    return np.tile(vector, width//len(vector))


def _observations(xp, bg, prefix, center, scale, feedback):
    past = xp.asarray(bg.before, dtype=xp.float32)
    if past.ndim != 2 or past.shape[1] != len(scale) or len(center) != len(scale):
        raise ValueError("历史观测的批次形状与标准化参数不符")
    past = (past-center)/scale
    if not feedback:
        return past, None, None
    current = xp.asarray(bg.during, dtype=xp.float32)
    delta = xp.asarray(prefix, dtype=xp.float32)
    if current.shape != past.shape or delta.ndim != 2 or delta.shape[1] != past.shape[1]:
        raise ValueError("第二次决策需要同一形状的六区力历史")
    return past, (current-center)/scale, delta/scale


def _distribution(xp, weights, stage, features, prior):
    hidden = xp.tanh(features @ weights[stage+"_in"] + weights[stage+"_in_bias"])
    logits = hidden @ weights[stage+"_out"] + weights[stage+"_out_bias"] + xp.log(prior)
    logits -= logits.max(axis=1, keepdims=True)
    values = xp.exp(logits)
    policy = values/values.sum(axis=1, keepdims=True)
    behavior = (1.-EXPLORE)*policy + EXPLORE*prior
    return hidden, policy, behavior


def _draw(xp, probability, uniforms):
    # Rounding of the last cumulative probability cannot introduce an out-of-range action.
    return (xp.cumsum(probability, axis=1)[:, :-1] <= uniforms[:, None]).sum(axis=1)


def _second(xp, past, current, delta, actions, indicators, feedback):
    observed = current+delta[actions] if feedback else past
    return xp.concatenate((past, observed, indicators[actions]), axis=1)


def _logit_gradient(xp, policy, behavior, selected, advantage):
    rows = xp.arange(len(selected))
    # For the fixed exploration mixture, d log p_mix(a) = p_learn(a)*(1-e)/p_mix(a) * d log p_learn(a).
    responsibility = (1.-EXPLORE)*policy[rows, selected]/behavior[rows, selected]
    gradient = -policy.copy()
    gradient[rows, selected] += 1.
    return gradient * (responsibility*advantage/len(selected))[:, None]


def _gradients(xp, weights, stage, features, hidden, policy, behavior, action, advantage):
    output = _logit_gradient(xp, policy, behavior, action, advantage)
    hidden_grad = (output @ weights[stage+"_out"].T) * (1.-hidden*hidden)
    return {stage+"_in": features.T @ hidden_grad, stage+"_in_bias": hidden_grad.sum(axis=0),
            stage+"_out": hidden.T @ output, stage+"_out_bias": output.sum(axis=0)}


def train(seed, bg, prefix, rewards, groups, center, scale, *, feedback, device, updates=400, batch_size=256):
    """Fit using only sampled terminal returns in N. Return portable NumPy weights and audit rows."""
    prior = group_prior(groups)
    n = len(prior)
    count, width = bg.before.shape
    center, scale = (_scale_vector(v, width) for v in (center, scale))
    if (not np.isfinite(center).all() or not np.isfinite(scale).all() or np.any(scale <= 0)
            or prefix.shape != (n,width) or rewards.shape != (count,n*n)):
        raise ValueError("缩放、动作前缀或终端收益表不符合两槽合同")
    xp, context = _backend(device)
    trace = []
    digest = hashlib.sha256()
    with context:
        past, current, delta = _observations(xp, bg, prefix, xp.asarray(center), xp.asarray(scale), feedback)
        p0 = xp.asarray(prior)
        score = xp.asarray(rewards, dtype=xp.float32)
        one_hot = xp.eye(n, dtype=xp.float32)
        weights = {k:xp.asarray(v) for k,v in _init(seed, width, n).items()}
        first_moment = {k:xp.zeros_like(v) for k,v in weights.items()}
        second_moment = {k:xp.zeros_like(v) for k,v in weights.items()}
        baseline = xp.asarray(0., dtype=xp.float32)
        samples = _samples(seed, count, updates, batch_size)
        for step, (index, uniforms) in enumerate(samples, 1):
            digest.update(index.astype("<i8", copy=False).tobytes())
            ix, uniforms = xp.asarray(index), xp.asarray(uniforms)
            x = past[ix]
            h1, p1, b1 = _distribution(xp, weights, "first", x, p0)
            a = _draw(xp, b1, uniforms[0])
            y = _second(xp, x, current[ix] if feedback else None, delta, a, one_hot, feedback)
            h2, p2, b2 = _distribution(xp, weights, "second", y, p0)
            b = _draw(xp, b2, uniforms[1])
            gain = score[ix, a*n+b]
            advantage = (gain-baseline)/NEWTON_SCALE
            gradient = _gradients(xp, weights, "first", x, h1, p1, b1, a, advantage)
            gradient.update(_gradients(xp, weights, "second", y, h2, p2, b2, b, advantage))
            for k, grad in gradient.items():
                m, v = first_moment[k], second_moment[k]
                m *= .9
                m += .1*grad
                v *= .999
                v += .001*grad*grad
                weights[k] += LEARNING_RATE*(m/(1.-.9**step))/(xp.sqrt(v/(1.-.999**step))+1e-8)
            mean_gain = gain.mean()
            baseline = .95*baseline + .05*mean_gain
            if step == 1 or step % 20 == 0 or step == updates:
                trace.append(dict(update=step, episodes=step*batch_size, decisions=2*step*batch_size,
                                  mean_sample_gain_N=float(mean_gain), background_sha256=digest.hexdigest()))
        host_weights = {k:_host(xp,v) for k,v in weights.items()}
    host_weights.update(prior=prior, center=center, scale=scale, feedback=np.array(feedback, dtype=bool))
    return host_weights, trace


def choose(weights, bg, prefix, *, feedback, device, permutation=None):
    if bool(weights["feedback"]) != feedback:
        raise ValueError("决策模式与冻结策略不符")
    xp, context = _backend(device)
    with context:
        w = {k:xp.asarray(v) for k,v in weights.items()}
        p0 = w["prior"]
        past, current, delta = _observations(xp, bg, prefix, w["center"], w["scale"], feedback)
        if permutation is not None:
            if not np.array_equal(np.sort(permutation), np.arange(len(past))):
                raise ValueError("错配观测须为完整的轨迹排列")
            ix = xp.asarray(permutation)
            past = past[ix]
            if feedback:
                current = current[ix]
        a = _distribution(xp, w, "first", past, p0)[1].argmax(axis=1)
        inputs = _second(xp, past, current, delta, a, xp.eye(len(p0), dtype=xp.float32), feedback)
        b = _distribution(xp, w, "second", inputs, p0)[1].argmax(axis=1)
        return _host(xp, a*len(p0)+b).astype(np.int64, copy=False)


def matched_random(seed, rewards, groups, *, updates=400, batch_size=256):
    """Use exactly the training scene draws and rollout count to pick one fixed sequence."""
    prior = group_prior(groups)
    n = len(prior)
    if rewards.ndim != 2 or rewards.shape[1] != n*n:
        raise ValueError("随机搜索需要合法动作对的终端收益表")
    cdf = prior.astype(float).cumsum()
    sums = np.zeros(n*n)
    counts = np.zeros(n*n, dtype=np.int64)
    digest = hashlib.sha256()
    for index, u in _samples(seed, len(rewards), updates, batch_size):
        digest.update(index.astype("<i8", copy=False).tobytes())
        a, b = np.searchsorted(cdf[:-1], u, side="right")
        pair = a*n+b
        sampled = np.asarray(rewards[index,pair], dtype=float)
        sums += np.bincount(pair, weights=sampled, minlength=n*n)
        counts += np.bincount(pair, minlength=n*n)
    eligible = counts >= 2
    # If a smoke-test budget contains no repeated sample, use the all-off baseline.
    means = np.divide(sums, counts, out=np.full_like(sums,-np.inf), where=eligible)
    off = list(groups).index("off")
    chosen = int(means.argmax()) if eligible.any() else off*n+off
    return chosen, dict(episodes=updates*batch_size, decisions=2*updates*batch_size,
                        unique_pairs=int(np.count_nonzero(counts)), eligible_pairs=int(eligible.sum()),
                        selected_count=int(counts[chosen]),
                        selected_mean_N=float(sums[chosen]/counts[chosen]) if counts[chosen] else None,
                        background_sha256=digest.hexdigest())

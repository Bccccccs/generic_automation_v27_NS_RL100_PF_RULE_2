"""Feedback actor-critic with a sampled port command and a committed hold duration."""
import numpy as np

from flow_control.taskc import long_rl, variable_flow_bank as bank
from flow_control.taskc.combo24_rl import _backend, _host, _scale_vector, group_prior
from flow_control.taskc.port_duration_bank import DURATIONS

TICKS = long_rl.TICKS
TAIL = long_rl.TAIL
WIDTHS = np.asarray(DURATIONS, dtype=np.int32)
EXPLORE = long_rl.EXPLORATION
LEARN = ("hidden", "hidden_bias", "actor", "actor_bias", "duration", "duration_bias",
         "command_duration", "critic", "critic_bias")


def _softmax(xp, logits):
    weights = xp.exp(logits - logits.max(1, keepdims=True))
    return weights / weights.sum(1, keepdims=True)


def initial(seed, groups, center, scale):
    rng = np.random.default_rng(seed)
    hidden = long_rl.HIDDEN
    n_actions = len(groups)
    return {
        "hidden": rng.normal(0., 86 ** -.5, (86, hidden)).astype(np.float32),
        "hidden_bias": np.zeros(hidden, dtype=np.float32),
        "actor": np.zeros((hidden, n_actions), dtype=np.float32),
        "actor_bias": np.zeros(n_actions, dtype=np.float32),
        "duration": np.zeros((hidden, len(WIDTHS)), dtype=np.float32),
        "duration_bias": np.zeros(len(WIDTHS), dtype=np.float32),
        "command_duration": np.zeros((n_actions, len(WIDTHS)), dtype=np.float32),
        "critic": np.zeros(hidden, dtype=np.float32),
        "critic_bias": np.zeros(1, dtype=np.float32),
        "center": _scale_vector(center, 60),
        "scale": _scale_vector(scale, 60),
        "log_prior": np.log(group_prior(groups)),
    }


def _features(xp, w, observed, last, remaining, step, slots):
    clock = xp.full((len(observed), 1), 1. - step / slots, dtype=xp.float32)
    return xp.concatenate(((observed - w["center"]) / w["scale"], last,
                           (remaining / DURATIONS[-1]).astype(xp.float32)[:, None], clock), axis=1)


def _route(xp, w, data, explore):
    h = xp.tanh(data @ w["hidden"] + w["hidden_bias"])
    prior = w["log_prior"]
    p = _softmax(xp, h @ w["actor"] + w["actor_bias"] + prior)
    behavior = (1. - EXPLORE) * p + EXPLORE * xp.exp(prior) if explore else p
    return h, p, behavior


def _duration(xp, w, h, action, allowed, explore):
    logits = h @ w["duration"] + w["duration_bias"] + w["command_duration"][action]
    p = _softmax(xp, xp.where(allowed, logits, -xp.inf))
    behavior = (1. - EXPLORE) * p + EXPLORE * (allowed / allowed.sum()).astype(p.dtype) if explore else p
    return p, behavior


def decision(weights, observed, commands, previous, step, slots):
    """Choose a new command using only the preceding 100 ms of six-zone force."""
    history = np.asarray(observed, dtype=np.float32).reshape(1, 10, 10, 6).mean(2).reshape(1, 60)
    last = np.asarray(commands[previous:previous+1], dtype=np.float32) / bank.MAX_FLOW
    x = _features(np, weights, history, last, np.zeros(1, dtype=np.int32), step, slots)
    h, p, _ = _route(np, weights, x, False)
    action = p.argmax(1)
    width, _ = _duration(np, weights, h, action, WIDTHS <= slots-step, False)
    return int(action[0]), DURATIONS[int(width.argmax(1)[0])]


class Environment:
    def __init__(self, xp, backgrounds, commands, profiles):
        self.xp = xp
        data = xp.asarray(backgrounds, dtype=xp.float32).reshape(len(backgrounds), -1, TICKS, 6)
        self.observed = data.reshape(len(backgrounds), -1, 10, 10, 6).mean(3).reshape(len(backgrounds), -1, 60)
        self.off = data[:, 1:].sum(3, dtype=xp.float64)
        self.slots = self.off.shape[1] - TAIL
        self.response = bank.Response(xp, profiles["routes"], profiles["on"], profiles["release"],
                                      profiles["mapping"], profiles["attenuation"])
        self.route = xp.asarray(profiles["action_route"])
        self.scale = xp.asarray(profiles["action_scale"])
        self.commands = xp.asarray(commands, dtype=xp.float32) / bank.MAX_FLOW
        self.mass = xp.asarray(abs(commands).sum(1) * .1)
        self.widths = xp.asarray(WIDTHS)

    def episode(self, w, indices, uniforms=None):
        xp, slots = self.xp, self.slots
        b, n = len(indices), len(self.commands)
        off = self.off[indices]
        observation = self.observed[indices]
        next_obs = observation[:, 0]
        on = xp.empty_like(off)
        action = xp.zeros(b, dtype=xp.int32)
        left = xp.zeros_like(action)
        zero = xp.zeros_like(action)
        actions = xp.empty((slots,b), dtype=xp.int32)
        durations = xp.zeros_like(actions)
        explore = uniforms is not None
        if explore:
            shapes = dict(x=86, h=long_rl.HIDDEN, p=n, behavior=n, width=len(WIDTHS), wide=len(WIDTHS))
            trace = {k: xp.empty((slots,b,size), dtype=xp.float32) for k, size in shapes.items()}
            trace["pick"] = xp.empty_like(actions)
            trace["width_pick"] = xp.empty_like(actions)
        self.response.reset(b)
        for step in range(slots + TAIL):
            if step < slots:
                start = left == 0
                x = _features(xp, w, next_obs, self.commands[action], left, step, slots)
                h, p, behavior = _route(xp, w, x, explore)
                pick = long_rl._draw(xp, behavior, uniforms[step,:,0]) if explore else p.argmax(1)
                width, wide = _duration(xp, w, h, pick, self.widths <= slots-step, explore)
                hold = long_rl._draw(xp, wide, uniforms[step,:,1]) if explore else width.argmax(1)
                action = xp.where(start, pick, action).astype(xp.int32)
                actual_width = self.widths[hold]
                left = xp.where(start, actual_width, left) - 1
                actions[step] = action
                durations[step] = xp.where(start, actual_width, 0)
                if explore:
                    trace["x"][step], trace["h"][step] = x, h
                    trace["p"][step], trace["behavior"][step] = p, behavior
                    trace["width"][step], trace["wide"][step] = width, wide
                    trace["pick"][step], trace["width_pick"][step] = pick, hold
            else:
                action = zero
            wave = self.response.step(self.route[action], self.scale[action], step)
            on[:,step] = off[:,step] + wave.sum(2, dtype=xp.float64)
            if step + 1 < slots:
                next_obs = observation[:,step+1] + wave.reshape(b,10,10,6).mean(2).reshape(b,60)
        off_rms = off.reshape(b, -1).std(1)
        gain = off_rms - on.reshape(b, -1).std(1)
        result = dict(actions=actions.T, durations=durations.T, gain=gain, mass=self.mass[actions].sum(0))
        if not explore:
            return result
        counts = TICKS * xp.arange(1, slots + TAIL + 1)
        def prefix(wave):
            total = wave.sum(2).cumsum(1)
            energy = (wave * wave).sum(2).cumsum(1) - total * total / counts
            return xp.sqrt(xp.maximum(energy, 0.) / counts[-1])
        past = (prefix(off) - prefix(on))[:, :slots-1].T
        trace["returns"] = (gain - xp.concatenate((xp.zeros((1,b)), past), axis=0)) / long_rl.VALUE_SCALE
        trace["starts"] = durations > 0
        return result, trace


def _gradient(xp, w, trace):
    x, h, p, behavior, width, wide = (trace[k].reshape(-1, trace[k].shape[-1])
                                     for k in ("x","h","p","behavior","width","wide"))
    route, hold, starts = (trace[k].ravel() for k in ("pick","width_pick","starts"))
    idx = xp.arange(len(route))
    target = trace["returns"].ravel().astype(xp.float32)
    advantage = target - (h @ w["critic"] + w["critic_bias"])
    count = starts.sum()
    mean = (advantage * starts).sum() / count
    spread = xp.sqrt((((advantage - mean)**2) * starts).sum() / count)
    weight = (advantage - mean) * starts / (xp.maximum(spread, .01) * count)
    dr, dd = -p.copy(), -width.copy()
    dr[idx,route] += 1.
    dd[idx,hold] += 1.
    dr *= ((1. - EXPLORE) * weight * p[idx,route] / behavior[idx,route])[:,None]
    dd *= ((1. - EXPLORE) * weight * width[idx,hold] / wide[idx,hold])[:,None]
    dvalue = .5 * advantage / len(route)
    dh = (dr @ w["actor"].T + dd @ w["duration"].T + dvalue[:,None]*w["critic"]) * (1. - h*h)
    duration_table = xp.zeros_like(w["command_duration"])
    xp.add.at(duration_table, route, dd)
    return dict(hidden=x.T @ dh, hidden_bias=dh.sum(0), actor=h.T @ dr, actor_bias=dr.sum(0),
                duration=h.T @ dd, duration_bias=dd.sum(0), command_duration=duration_table,
                critic=h.T @ dvalue, critic_bias=dvalue.sum().reshape(1))


def train(seed, groups, centre, scale, backgrounds, selection, commands, profiles, device,
          checkpoints, batch, checkpoint, progress, restored=None):
    xp, context = _backend(device)
    size = len(commands) * (max(DURATIONS) + 1)
    with context:
        env = Environment(xp, backgrounds, commands, profiles)
        validation = Environment(xp, selection, commands, profiles)
        w = {k: xp.asarray(v) for k,v in initial(seed, groups, centre, scale).items()}
        m = {k: xp.zeros_like(w[k]) for k in LEARN}
        v = {k: xp.zeros_like(w[k]) for k in LEARN}
        counts = xp.zeros(size, dtype=xp.int64)
        start = 0
        if restored is not None:
            start = int(restored["update"])
            for k in w:
                w[k] = xp.asarray(restored[f"weight_{k}"])
            for k in LEARN:
                m[k], v[k] = xp.asarray(restored[f"adam_m_{k}"]), xp.asarray(restored[f"adam_v_{k}"])
            counts = xp.asarray(restored["coverage"])
        for update in range(start + 1, max(checkpoints) + 1):
            rng = np.random.default_rng(np.random.SeedSequence([seed, update, 20261128]))
            indices = xp.asarray(rng.integers(len(backgrounds), size=batch))
            random = xp.asarray(rng.random((env.slots, batch, 2), dtype=np.float32))
            result, trace = env.episode(w, indices, random)
            gradients = _gradient(xp, w, trace)
            for k, grad in gradients.items():
                m[k] = .9*m[k] + .1*grad
                v[k] = .999*v[k] + .001*grad*grad
                w[k] += long_rl.LEARNING_RATE * m[k] / (1. - .9**update) / (xp.sqrt(v[k] / (1. - .999**update)) + 1e-8)
            durations = result["durations"].ravel()
            combo = result["actions"].ravel() * (max(DURATIONS) + 1) + durations
            counts += xp.bincount(combo, weights=(durations != 0).astype(xp.float32), minlength=size).astype(xp.int64)
            if update == 1 or update % 50 == 0 or update in checkpoints:
                progress(update, float(result["gain"].mean()), float(result["mass"].mean()),
                         int(xp.count_nonzero(counts)))
            if update in checkpoints:
                scored = validation.episode(w, xp.arange(len(selection)))
                frozen = {k: _host(xp, value) for k,value in w.items()}
                if not all(np.isfinite(value).all() for value in frozen.values()):
                    raise ValueError("策略权重出现非有限值")
                checkpoint(update, frozen, float(scored["gain"].mean()), float(scored["mass"].mean()),
                           dict(update=update, coverage=_host(xp, counts),
                                **{f"weight_{k}": value for k,value in frozen.items()},
                                **{f"adam_m_{k}": _host(xp,value) for k,value in m.items()},
                                **{f"adam_v_{k}": _host(xp,value) for k,value in v.items()}))

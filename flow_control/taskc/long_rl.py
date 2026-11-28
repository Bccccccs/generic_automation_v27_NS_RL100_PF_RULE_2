"""Shared multi-step actor–critic and a continuous finite-memory rollout environment."""
from functools import lru_cache
import hashlib
from numbers import Integral

import numpy as np

from flow_control.taskc.combo24_rl import _backend, _host, _scale_vector, group_prior

TICKS = 100  # One 100 ms control interval on the 1 ms training grid.
TAIL = 3
MASS_UNIT = .0715
HIDDEN = 64
LAMBDA = .90
# The value head predicts future gains in kN.
VALUE_SCALE = 1000.
EXPLORATION = .08
LEARNING_RATE = .0015


def budget_units(slots):
    if slots < 1:
        raise ValueError("长回合至少需要一个决策")
    return 4 * int(slots) // 5


def validate_prefix_limit(prefix_limit, slots):
    """Optional (number of restricted slots, cumulative mass cap in units)."""
    if prefix_limit is not None:
        count, units = prefix_limit
        if (not isinstance(count, Integral) or not isinstance(units, Integral)
                or not 0 < count <= slots or not 0 <= units <= budget_units(slots)):
            raise ValueError("前段槽数或累计气量上限无效")


def _available_budget(remaining, step, slots, prefix_limit):
    if prefix_limit is None or step >= prefix_limit[0]:
        return remaining
    # The same total counter follows the trajectory after the prefix cap expires.
    return remaining - (budget_units(slots) - prefix_limit[1])


def units(actions):
    a = np.asarray(actions, dtype=float)
    if a.ndim != 2 or a.shape[1] != 24 or not np.isfinite(a).all() or a[0].any():
        raise ValueError("长回合动作必须为首项全关的有限 24 口目录")
    mass = abs(a).sum(1)*.1
    n = np.rint(mass/MASS_UNIT).astype(np.int32)
    if not np.allclose(mass, n*MASS_UNIT, atol=1e-9, rtol=0) or n.max() > 2:
        raise ValueError("每槽质量须为 0、1 或 2 个 0.0715 kg 单位")
    return n


def directional_mass_kg(actions):
    """Per-slot blowing and suction in kg, reported as two positive magnitudes."""
    commands = np.asarray(actions, dtype=float)
    return .1 * np.column_stack((np.maximum(commands, 0).sum(1), np.maximum(-commands, 0).sum(1)))


@lru_cache(maxsize=8)
def _hold_mask(packed, count):
    # A level persisting on one port is a single physical pulse, even across different catalogue IDs.
    a = np.frombuffer(packed, dtype=np.float64).reshape(count,24)
    same = (a[:,None,:] == a[None,:,:]) & (a[None,:,:] != 0)
    return ~(same[:,:,None,:] & same[None,:,:,:]).any(-1)


def _constants(xp, actions, prior):
    a = np.ascontiguousarray(actions, dtype=np.float64)
    return (xp.asarray(units(a)), xp.asarray(_hold_mask(a.tobytes(),len(a))),
            xp.asarray(prior, dtype=xp.float32), xp.eye(len(a),dtype=xp.float32))


def _allowed(constants, previous, previous2, remaining):
    cost, holds, prior, _ = constants
    valid = holds[previous2,previous]
    if remaining is not None:
        valid &= cost[None,:] <= remaining[:,None]
    group_mass = valid * prior
    return valid, group_mass/group_mass.sum(axis=1,keepdims=True)


def _draw(xp, pdf, u):
    # Use the last positive category when cumulative floating point error leaves a tiny gap.
    cdf = xp.cumsum(pdf, axis=1, dtype=xp.float64)
    return (cdf[:,:-1] <= (u*cdf[:,-1])[:,None]).sum(1)


def _decision_budget(remaining_units, uncapped, prefix_limit):
    if uncapped:
        if remaining_units is not None or prefix_limit is not None:
            raise ValueError("无累计预算模式不接收剩余额度或前段限额")
        return None
    if remaining_units is None:
        raise ValueError("有预算模式需要全回合剩余额度")
    return np.atleast_1d(remaining_units)


def random_decision(actions,groups,previous,previous2,remaining_units,uniforms,*,step=None,slots=None,prefix_limit=None,
                    uncapped=False):
    previous, previous2, u = map(np.atleast_1d,(previous,previous2,uniforms))
    remaining = _decision_budget(remaining_units, uncapped, prefix_limit)
    if np.any((u < 0) | (u >= 1)):
        raise ValueError("随机动作输入须在 [0,1) 内")
    constants = _constants(np,actions,group_prior(groups))
    if prefix_limit is not None:
        if not isinstance(step, Integral) or not isinstance(slots, Integral) or not 0 <= step < slots:
            raise ValueError("受限随机动作需要当前槽和总槽数")
        validate_prefix_limit(prefix_limit, slots)
        remaining = _available_budget(remaining, step, slots, prefix_limit)
        if (remaining < 0).any():
            raise ValueError("已用气量超过前段上限")
    _, prior = _allowed(constants,previous,previous2,remaining)
    return _draw(np,prior,u)


def _features(xp, obs, previous, remaining, step, slots, weights, eye, feedback):
    scaled = (obs-weights["center"])/weights["scale"] if feedback else xp.zeros_like(obs)
    if remaining is None:
        time = xp.full((len(obs),1), 1.-step/slots, dtype=xp.float32)
        return xp.concatenate((scaled, eye[previous], time), axis=1)
    mass = (remaining.astype(xp.float32)/max(budget_units(slots),1))[:,None]
    time = xp.full_like(mass, 1.-step/slots)
    return xp.concatenate((scaled, eye[previous], time, mass), axis=1)


def _forward(xp, weights, x, mask, prior):
    hidden = xp.tanh(x @ weights["hidden"] + weights["hidden_bias"])
    logit = hidden @ weights["actor"] + weights["actor_bias"] + weights["log_prior"]
    logit = xp.where(mask, logit, -1.e20)
    score = xp.exp(logit - logit.max(1,keepdims=True))
    p = score/score.sum(1,keepdims=True)
    sampled = (1.-EXPLORATION)*p + EXPLORATION*prior
    return hidden, p, sampled


def decision(weights, history, actions, previous, previous2, remaining_units, step, slots, *,
             feedback=True, prefix_limit=None, uncapped=False):
    """Greedy CPU decision given observed 1 ms force rows, before applying the next action."""
    history = np.asarray(history, dtype=np.float32)
    if history.ndim==2:
        history = history[None,:,:]
    if history.shape[1:] != (TICKS,6) or not 0 <= step < slots:
        raise ValueError("决策须取得上一槽的 100×6 个力样本")
    if bool(weights["feedback"]) != feedback:
        raise ValueError("策略权重与反馈模式不符")
    if bool(weights.get("uncapped", False)) != uncapped:
        raise ValueError("策略权重与累计预算模式不符")
    a, a2 = map(np.atleast_1d,(previous,previous2))
    mass = _decision_budget(remaining_units, uncapped, prefix_limit)
    const = _constants(np,actions,np.exp(weights["log_prior"]))
    validate_prefix_limit(prefix_limit, slots)
    available = _available_budget(mass, step, slots, prefix_limit)
    if prefix_limit is not None and (available < 0).any():
        raise ValueError("已用气量超过前段上限")
    mask, prior = _allowed(const,a,a2,available)
    obs = history.reshape(len(history),10,10,6).mean(2).reshape(len(history),60)
    x = _features(np,obs,a,mass,step,slots,weights,const[-1],feedback)
    return _forward(np,weights,x,mask,prior)[1].argmax(1)


def _new(seed,n,prior,center,scale,feedback,uncapped=False):
    rng = np.random.default_rng(seed)
    width = 60+n+2
    weights = dict(hidden=rng.normal(0.,width**-.5,(width,HIDDEN)).astype(np.float32),
                hidden_bias=np.zeros(HIDDEN,np.float32),actor=np.zeros((HIDDEN,n),np.float32),
                actor_bias=np.zeros(n,np.float32),critic=np.zeros(HIDDEN,np.float32),
                critic_bias=np.zeros(1,np.float32),log_prior=np.log(prior),
                center=_scale_vector(center,60), scale=_scale_vector(scale,60),feedback=np.asarray(feedback))
    if uncapped:
        # Matched seeds retain the same draws for every shared input feature.
        weights["hidden"] = weights["hidden"][:-1].copy()
        weights["uncapped"] = np.asarray(True)
    return weights


class _Environment:
    def __init__(self,xp,bg,kernels,initial,actions,groups,prefix_limit=None,uncapped=False):
        if bg.ndim!=3 or bg.shape[2]!=6 or bg.shape[1]%TICKS or bg.shape[1] < 5*TICKS:
            raise ValueError("背景须含历史槽、控制槽及 3 个恢复槽，采样为六区 1 ms")
        n = len(actions)
        if kernels.ndim!=5 or kernels.shape[:2]!=(n,n) or kernels.shape[3:]!=(TICKS,6):
            raise ValueError("转移动作核须为 A×A×K×100×6")
        if initial.shape != kernels.shape[1:] or kernels.shape[2] < 1:
            raise ValueError("初始动作核与转移核尺寸不匹配")
        self.xp = xp
        self.slots = bg.shape[1]//TICKS-1-TAIL
        if uncapped and prefix_limit is not None:
            raise ValueError("无累计预算模式不接收前段限额")
        validate_prefix_limit(prefix_limit, self.slots)
        self.prefix_limit = prefix_limit
        self.uncapped = uncapped
        self.directional_mass = xp.asarray(directional_mass_kg(actions)) if uncapped else None
        self.constants = _constants(xp,actions,group_prior(groups))
        self.kernels = xp.asarray(kernels, dtype=xp.float32)
        self.initial = xp.asarray(initial, dtype=xp.float32)
        wave = xp.asarray(bg,dtype=xp.float32)
        chunks = wave.reshape(len(bg),-1,TICKS,6)
        self.obs = chunks.reshape(len(bg),-1,10,10,6).mean(3).reshape(len(bg),-1,60)
        self.off = chunks[:,1:].sum(-1,dtype=xp.float64)

    def episode(self,weights,indices,mode,uniforms=None):
        xp, slots, k = self.xp,self.slots,self.kernels.shape[2]
        bg = self.obs[indices]
        off = self.off[indices]
        b = len(indices)
        cost, _, _, eye = self.constants
        mass = None if self.uncapped else xp.full(b,budget_units(slots),dtype=xp.int32)
        prev = xp.zeros(b,dtype=xp.int32)
        prev2 = prev.copy()
        future = xp.zeros((b,k,TICKS,6),dtype=xp.float32)
        delta = xp.empty_like(off)
        observed = bg[:,0]
        seq = xp.empty((slots,b),dtype=xp.int32)
        training = mode == "sample"
        if training:
            cache = {key:xp.empty((slots,b,size),dtype=xp.float32) for key,size in
                     (("x",weights["hidden"].shape[0]),("h",HIDDEN),("p",len(eye)),("behavior",len(eye)))}
        feedback = bool(weights["feedback"]) if mode in ("sample","feedback","clock") else False
        for s in range(slots+TAIL):
            if s >= slots or mode=="off":
                a = xp.zeros_like(prev)
            else:
                available = _available_budget(mass, s, slots, self.prefix_limit)
                valid,prior = _allowed(self.constants,prev,prev2,available)
                if mode == "random":
                    a = _draw(xp,prior,uniforms[s])
                else:
                    x = _features(xp,observed,prev,mass,s,slots,weights,eye,feedback)
                    h,p,behavior = _forward(xp,weights,x,valid,prior)
                    if training:
                        a = _draw(xp,behavior,uniforms[s])
                        cache["x"][s],cache["h"][s] = x,h
                        cache["p"][s],cache["behavior"][s] = p,behavior
                    else:
                        a = p.argmax(1)
            future += self.initial[a] if s == 0 else self.kernels[prev,a]
            current = future[:,0]
            delta[:,s] = current.sum(-1,dtype=xp.float64)
            if s+1 < slots and feedback:
                measured_delta = current.reshape(b,10,10,6).mean(2).reshape(b,60)
                observed = bg[:,s+1] + measured_delta
            if s < slots:
                seq[s] = a
            if mass is not None:
                mass -= cost[a]
            prev2,prev = prev,a
            future = xp.roll(future,-1,axis=1)
            future[:,-1].fill(0.)
        on = off + delta
        rms_off = off.reshape(b,-1).std(1)
        rms_on = on.reshape(b,-1).std(1)
        result = dict(sequences=seq.T,gain_N=rms_off-rms_on,rms_off_N=rms_off,rms_on_N=rms_on)
        if mass is None:
            blowing, suction = self.directional_mass[seq].sum(0).T
            result.update(mass_kg=blowing+suction, blowing_mass_kg=blowing, suction_mass_kg=suction)
        else:
            result["mass_kg"] = (budget_units(slots)-mass)*MASS_UNIT
        if training:
            count = TICKS*xp.arange(1,slots+TAIL+1)[None,:]
            def potential(wave):
                total = wave.sum(2).cumsum(1)
                energy = (wave*wave).sum(2).cumsum(1)-total*total/count
                return xp.sqrt(xp.maximum(energy,0.)/count[0,-1])
            gain = potential(off)-potential(on)
            # Collapse the entire mandatory recovery into the last transition.
            terminal = result["gain_N"][:,None]
            rewards = xp.diff(xp.concatenate((xp.zeros((b,1)),gain[:,:slots-1],terminal),axis=1),axis=1)
            cache.update(actions=seq,rewards=(rewards.T/VALUE_SCALE).astype(xp.float32))
            return result,cache
        return result


def _gae(xp, rewards, values, gae_lambda):
    """Compute undiscounted GAE with zero terminal bootstrap."""
    next_value = xp.zeros_like(rewards[0])
    running = next_value.copy()
    advantage = xp.empty_like(rewards)
    for t in reversed(range(len(rewards))):
        running = rewards[t] + next_value - values[t] + gae_lambda*running
        advantage[t] = running
        next_value = values[t]
    return advantage


def _gradient(xp,w,cache,gae_lambda):
    x,h,p,b = (cache[k].reshape(-1,cache[k].shape[-1]) for k in ("x","h","p","behavior"))
    acts = cache["actions"].ravel()
    r = cache["rewards"]
    values = (h @ w["critic"] + w["critic_bias"]).reshape(r.shape)
    adv = _gae(xp,r,values,gae_lambda).ravel()
    normalized = (adv-adv.mean())/xp.maximum(adv.std(),.01)
    rows = xp.arange(len(acts))
    selected = p[rows,acts]*(1.-EXPLORATION)/b[rows,acts]
    dlog = -p.copy()
    dlog[rows,acts] += 1.
    dlog *= (normalized*selected/len(acts))[:,None]
    # The critic regresses to the detached lambda return, V + advantage.
    dvalue = .5*adv/len(acts)
    dh = (dlog @ w["actor"].T + dvalue[:,None]*w["critic"]) * (1.-h*h)
    gradient = dict(hidden=x.T@dh, hidden_bias=dh.sum(0), actor=h.T@dlog, actor_bias=dlog.sum(0),
                    critic=h.T@dvalue,critic_bias=dvalue.sum().reshape(1))
    return gradient


def train(seed,bg,kernels,initial,actions,groups,center,scale,*,device,updates,batch_size,feedback=True,progress=None,
          prefix_limit=None,gae_lambda=LAMBDA,uncapped=False):
    if updates < 1 or batch_size < 1 or len(bg)<1:
        raise ValueError("至少需要一个背景、回合和更新")
    if not 0 <= gae_lambda <= 1:
        raise ValueError("GAE λ 须在 [0, 1] 内")
    source = _new(seed,len(actions),group_prior(groups),center,scale,feedback,uncapped)
    if not np.isfinite(source["center"]).all() or not np.all(source["scale"]>0):
        raise ValueError("反馈归一化参数不正确")
    scenes = np.random.default_rng(np.random.SeedSequence([seed,1]))
    draws = np.random.default_rng(np.random.SeedSequence([seed,2]))
    xp,ctx = _backend(device)
    digest,trace = hashlib.sha256(),[]
    with ctx:
        env = _Environment(xp,bg,kernels,initial,actions,groups,prefix_limit,uncapped)
        w = {k:xp.asarray(v) for k,v in source.items()}
        learned = ("hidden","hidden_bias","actor","actor_bias","critic","critic_bias")
        m = {k:xp.zeros_like(w[k]) for k in learned}
        v = {k:xp.zeros_like(w[k]) for k in learned}
        for i in range(1,updates+1):
            idx = scenes.integers(len(bg),size=batch_size,dtype=np.int64)
            digest.update(idx.astype("<i8",copy=False).tobytes())
            uniforms = xp.asarray(draws.random((env.slots,batch_size)))
            result,cache = env.episode(w,xp.asarray(idx),"sample",uniforms)
            gradient = _gradient(xp,w,cache,gae_lambda)
            for k,g in gradient.items():
                m[k] *= .9
                m[k] += .1*g
                v[k] *= .999
                v[k] += .001*g*g
                w[k] += LEARNING_RATE*(m[k]/(1.-.9**i))/(xp.sqrt(v[k]/(1.-.999**i)) + 1e-8)
            if i==1 or i%20==0 or i==updates:
                p = cache["behavior"]
                row = dict(update=i,episodes=i*batch_size,decisions=i*batch_size*env.slots,
                           mean_sample_gain_N=float(result["gain_N"].mean()),mean_mass_kg=float(result["mass_kg"].mean()),
                           mean_entropy=float(-(p*xp.log(xp.maximum(p,1e-20))).sum(-1).mean()),
                           background_sha256=digest.hexdigest())
                if uncapped:
                    row.update(mean_blowing_mass_kg=float(result["blowing_mass_kg"].mean()),
                               mean_suction_mass_kg=float(result["suction_mass_kg"].mean()))
                trace.append(row)
                if progress:
                    progress(row)
        saved = {k:_host(xp,val) for k,val in w.items()}
    return saved,trace


def rollout(weights,bg,kernels,initial,actions,groups,*,device,mode="feedback",seed=0,prefix_limit=None,uncapped=False):
    if mode not in ("feedback","random","clock","off"):
        raise ValueError("未知策略模式")
    if mode in ("feedback","clock"):
        if bool(weights["feedback"]) != (mode=="feedback"):
            raise ValueError("反馈模式与冻结权重不符")
        if bool(weights.get("uncapped", False)) != uncapped:
            raise ValueError("策略权重与累计预算模式不符")
    xp,ctx = _backend(device)
    rng = np.random.default_rng(seed)
    with ctx:
        env = _Environment(xp,bg,kernels,initial,actions,groups,prefix_limit,uncapped)
        w = {k:xp.asarray(v) for k,v in weights.items()}
        n = len(bg)
        draws = rng.random((env.slots,n)) if mode=="random" else None
        parts = []
        for lo in range(0,n,128):
            hi = min(lo+128,n)
            result = env.episode(w,xp.arange(lo,hi),mode,xp.asarray(draws[:,lo:hi]) if draws is not None else None)
            parts.append({k:_host(xp,v) for k,v in result.items()})
    return {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}

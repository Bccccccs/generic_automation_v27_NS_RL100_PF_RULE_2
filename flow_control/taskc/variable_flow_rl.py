"""Actor–critic with shared routes and stochastic continuous single-port amplitude."""
import hashlib

import numpy as np

from flow_control.taskc import long_rl
from flow_control.taskc.combo24_rl import _backend, _host, _scale_vector, group_prior
from flow_control.taskc.variable_flow_bank import MAX_FLOW, Response

LEVELS = (-1., -.5, .5, 1., 0.)
SIGMA = .4
HIDDEN = long_rl.HIDDEN
TICKS = long_rl.TICKS
TAIL = long_rl.TAIL


def command(catalogue_commands, route, flow_kg_s):
    rows = np.asarray(catalogue_commands, dtype=float)
    if not 0 <= route < len(rows) or not np.isfinite(flow_kg_s) or abs(flow_kg_s)>MAX_FLOW:
        raise ValueError("动作路由或流量越界")
    if 1 <= route <= 24:
        q = np.zeros(24, dtype=float)
        q[route-1] = flow_kg_s
        return q
    if flow_kg_s != 0:
        raise ValueError("固定双口或全关的单口幅值必须为零")
    return rows[route].copy()


def _softmax(xp, z):
    p = xp.exp(z - z.max(1,keepdims=True))
    return p/p.sum(1,keepdims=True)


def _features(xp, weights, observed, eye, previous, level, step, slots):
    forces = (observed-weights["center"])/weights["scale"]
    clock = xp.full((len(observed),1),1.-step/slots,dtype=xp.float32)
    return xp.concatenate((forces,eye[previous],clock,level[:,None]),axis=1)


def _route(xp, weights, x):
    h = xp.tanh(x @ weights["hidden"] + weights["hidden_bias"])
    p = _softmax(xp,h @ weights["route"] + weights["route_bias"] + weights["log_prior"])
    behavior = (1.-long_rl.EXPLORATION)*p + long_rl.EXPLORATION*xp.exp(weights["log_prior"])
    return h,p,behavior


def _amplitude(xp, weights, h, route, levels, rows, continuous, uniforms=None, noise=None):
    z = h @ weights["gate"] + weights["gate_bias"]
    if not continuous:
        z[:,4] = -1e20
    p = _softmax(xp,z)
    gate = p.argmax(1) if uniforms is None else long_rl._draw(xp,p,uniforms)
    port = xp.clip(route-1,0,23)
    mean = (h @ weights["mean"] + weights["mean_bias"])[rows,port]
    sample = mean if noise is None else mean+SIGMA*noise
    is_single = (route>0)&(route<=24)
    level = xp.where(gate==4,xp.clip(sample,-1.,1.),levels[gate])
    return xp.where(is_single,level,0.),p,gate,port,sample-mean


def _initial(seed, groups, center, scale, mode):
    rng = np.random.default_rng(seed)
    n = len(groups)
    width = 60+n+2
    return dict(hidden=rng.normal(0,width**-.5,(width,HIDDEN)).astype(np.float32),
                hidden_bias=np.zeros(HIDDEN,np.float32), route=np.zeros((HIDDEN,n),np.float32),
                route_bias=np.zeros(n,np.float32), gate=np.zeros((HIDDEN,5),np.float32),
                gate_bias=np.array([0,0,0,0,.5],np.float32), mean=np.zeros((HIDDEN,24),np.float32),
                mean_bias=np.zeros(24,np.float32), critic=np.zeros(HIDDEN,np.float32),
                critic_bias=np.zeros(1,np.float32), log_prior=np.log(group_prior(groups)),
                center=_scale_vector(center,60), scale=_scale_vector(scale,60), continuous=np.asarray(mode=="continuous"))


def decision(weights, history_1ms, previous_route, previous_flow_kg_s, step, slots=100):
    """CPU inference using only the prior completed slot and the previous command."""
    history = np.asarray(history_1ms,dtype=np.float32)
    n = len(weights["route_bias"])
    if (history.shape!=(TICKS,6) or not np.isfinite(history).all() or not 0<=step<slots
            or not 0<=previous_route<n or not np.isfinite(previous_flow_kg_s)
            or abs(previous_flow_kg_s)>MAX_FLOW or (not 1<=previous_route<=24 and previous_flow_kg_s!=0)):
        raise ValueError("变量流量策略的历史、上次动作或时钟无效")
    obs = history.reshape(1,10,10,6).mean(2).reshape(1,60)
    x = _features(np,weights,obs,np.eye(n,dtype=np.float32),np.array([previous_route]),
                  np.array([previous_flow_kg_s/MAX_FLOW],dtype=np.float32),step,slots)
    h,p,_ = _route(np,weights,x)
    route = p.argmax(1)
    level = _amplitude(np,weights,h,route,np.asarray(LEVELS,np.float32),np.arange(1),
                       bool(weights["continuous"]))[0]
    return int(route[0]),float(level[0])*MAX_FLOW


class Environment:
    def __init__(self,xp,bg,catalogue,response):
        self.xp,self.response = xp,response
        self.commands = xp.asarray(catalogue,dtype=xp.float64)
        self.eye = xp.eye(len(catalogue),dtype=xp.float32)
        self.levels = xp.asarray(LEVELS,dtype=xp.float32)
        records = xp.asarray(bg,dtype=xp.float32).reshape(len(bg),-1,TICKS,6)
        self.obs = records.reshape(len(bg),-1,10,10,6).mean(3).reshape(len(bg),-1,60)
        self.off = records[:,1:].sum(-1,dtype=xp.float64)
        self.slots = records.shape[1]-1-TAIL

    def episode(self,weights,indices,uniforms=None):
        xp,slots,response = self.xp,self.slots,self.response
        bg,off = self.obs[indices],self.off[indices]
        b,n = len(indices),len(self.eye)
        rows = xp.arange(b)
        response.reset(b)
        observed = bg[:,0]
        routes = xp.empty((slots,b),dtype=xp.int32)
        levels = xp.empty((slots,b),dtype=xp.float32)
        previous = xp.zeros(b,dtype=xp.int32)
        level = xp.zeros(b,dtype=xp.float32)
        off_route,off_level = previous,level
        on = xp.empty_like(off)
        if uniforms is not None:
            widths = dict(x=weights["hidden"].shape[0],h=HIDDEN,p=n,behavior=n,gate_p=5)
            cache = {k:xp.empty((slots,b,size),dtype=xp.float32) for k,size in widths.items()}
            cache["gate"] = xp.empty((slots,b),dtype=xp.int32)
            cache["residual"] = xp.empty((slots,b),dtype=xp.float32)
        continuous = bool(weights["continuous"])
        for step in range(slots+TAIL):
            if step < slots:
                x = _features(xp,weights,observed,self.eye,previous,level,step,slots)
                h,p,behavior = _route(xp,weights,x)
                if uniforms is None:
                    route = p.argmax(1)
                    level,*_ = _amplitude(xp,weights,h,route,self.levels,rows,continuous)
                else:
                    route = long_rl._draw(xp,behavior,uniforms[step,:,0])
                    level,gate_p,gate,_,residual = _amplitude(xp,weights,h,route,self.levels,rows,continuous,
                                 uniforms[step,:,1],uniforms[step,:,2])
                    cache["x"][step],cache["h"][step],cache["p"][step],cache["behavior"][step] = x,h,p,behavior
                    cache["gate_p"][step],cache["gate"][step],cache["residual"][step] = gate_p,gate,residual
                routes[step] = route
                levels[step] = level
                previous = route
            else:
                route,level = off_route,off_level
            wave = response.step(route,level,step)
            on[:,step] = off[:,step] + wave.sum(2,dtype=xp.float64)
            if step+1 < slots:
                observed = bg[:,step+1] + wave.reshape(b,10,10,6).mean(2).reshape(b,60)
        rms_off,on_rms = off.reshape(b,-1).std(1),on.reshape(b,-1).std(1)
        gain = rms_off-on_rms
        is_single = (routes>0)&(routes<=24)
        aligned = self.commands[routes] * .1
        positive = xp.maximum(aligned,0).sum(2)
        negative = xp.maximum(-aligned,0).sum(2)
        blow = xp.where(is_single,xp.maximum(levels,0)*(.1*MAX_FLOW),positive).sum(0,dtype=xp.float64)
        suck = xp.where(is_single,xp.maximum(-levels,0)*(.1*MAX_FLOW),negative).sum(0,dtype=xp.float64)
        result = dict(routes=routes.T,levels=levels.T,gain_N=gain,off_N=rms_off,on_N=on_rms,
                      blowing_kg=blow,suction_kg=suck)
        if uniforms is None:
            return result
        count = TICKS*xp.arange(1,slots+TAIL+1)[None,:]
        def potential(wave):
            total = wave.sum(2).cumsum(1)
            energy = (wave*wave).sum(2).cumsum(1)-total*total/count
            return xp.sqrt(xp.maximum(energy,0.)/count[0,-1])
        partial = (potential(off)-potential(on))[:,:slots-1]
        reward = xp.diff(xp.concatenate((xp.zeros((b,1)),partial,gain[:,None]),axis=1),axis=1).T
        cache.update(rewards=(reward/long_rl.VALUE_SCALE).astype(xp.float32), routes=routes)
        return result,cache


def _gradient(xp,w,cache):
    x,h,p,behavior,gate_p = (cache[k].reshape(-1,cache[k].shape[-1])
                               for k in ("x","h","p","behavior","gate_p"))
    route,gate,noise = (cache[k].ravel() for k in ("routes","gate","residual"))
    single = (route>0)&(route<=24)
    port = xp.clip(route-1,0,23)
    reward = cache["rewards"]
    value = (h@w["critic"]+w["critic_bias"]).reshape(reward.shape)
    adv = long_rl._gae(xp,reward,value,1.).ravel()
    size = len(route)
    idx = xp.arange(size)
    normalized = (adv-adv.mean())/xp.maximum(adv.std(),.01)/size
    route_weight = (1.-long_rl.EXPLORATION)*p[idx,route]/behavior[idx,route]
    dr = -p.copy()
    dr[idx,route] += 1.
    dr *= (normalized*route_weight)[:,None]
    dg = -gate_p.copy()
    dg[idx,gate] += 1.
    dg *= (normalized*single)[:,None]
    dm = xp.zeros((size,24),dtype=xp.float32)
    dm[idx,port] = normalized*single*(gate==4)*noise/(SIGMA*SIGMA)
    dv = .5*adv/size
    dh = (dr @ w["route"].T + dg @ w["gate"].T + dm @ w["mean"].T + dv[:,None]*w["critic"]) * (1.-h*h)
    return dict(hidden=x.T@dh,hidden_bias=dh.sum(0),route=h.T@dr,route_bias=dr.sum(0),
                gate=h.T@dg,gate_bias=dg.sum(0),mean=h.T@dm,mean_bias=dm.sum(0),
                critic=h.T@dv,critic_bias=dv.sum().reshape(1))


def fit(seed, mode, bg, commands, groups, params, center, scale, *, device, updates, batch_size, progress):
    initial = _initial(seed,groups,center,scale,mode)
    scenes = np.random.default_rng(np.random.SeedSequence([seed,1]))
    uniforms = np.random.default_rng(np.random.SeedSequence([seed,2]))
    gaussian = np.random.default_rng(np.random.SeedSequence([seed,3]))
    xp,ctx = _backend(device)
    digest,history = hashlib.sha256(),[]
    learn = ("hidden","hidden_bias","route","route_bias","gate","gate_bias","mean","mean_bias","critic","critic_bias")
    with ctx:
        env = Environment(xp,bg,commands,Response(xp,commands,*params))
        w = {k:xp.asarray(v) for k,v in initial.items()}
        m = {k:xp.zeros_like(w[k]) for k in learn}
        v = {k:xp.zeros_like(w[k]) for k in learn}
        for update in range(1,updates+1):
            indices = scenes.integers(len(bg),size=batch_size,dtype=np.int64)
            digest.update(indices.astype("<i8",copy=False).tobytes())
            shape = (env.slots,batch_size)
            draws = np.empty((*shape,3),dtype=np.float32)
            draws[:,:,:2] = uniforms.random((*shape,2),dtype=np.float32)
            draws[:,:,2] = gaussian.standard_normal(shape,dtype=np.float32)
            result,cache = env.episode(w,xp.asarray(indices),xp.asarray(draws))
            grad = _gradient(xp,w,cache)
            for k,g in grad.items():
                m[k] *= .9
                m[k] += .1*g
                v[k] *= .999
                v[k] += .001*g*g
                w[k] += long_rl.LEARNING_RATE*(m[k]/(1.-.9**update))/(xp.sqrt(v[k]/(1.-.999**update))+1.e-8)
            if update==1 or update%20==0 or update==updates:
                row = dict(update=update,decisions=update*batch_size*env.slots,episodes=update*batch_size,
                           gain_N=float(result["gain_N"].mean()),blowing_kg=float(result["blowing_kg"].mean()),
                           suction_kg=float(result["suction_kg"].mean()),background_sha256=digest.hexdigest())
                history.append(row)
                progress(row)
        return {k:_host(xp,value) for k,value in w.items()},history


def rollout(weights,bg,commands,params,device):
    xp,ctx = _backend(device)
    with ctx:
        env = Environment(xp,bg,commands,Response(xp,commands,*params))
        w = {k:xp.asarray(v) for k,v in weights.items()}
        result = env.episode(w,xp.arange(len(bg)))
        return {k:_host(xp,v) for k,v in result.items()}

"""Run-length response profiles for training variable-flow feedback."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
import torch

from flow_control.cli.taskb_deep24 import load_bundle
from flow_control.rom import taskb_deep24 as deep, taskb_spatial_refine as local
from flow_control.taskc.combo24_bank import MODELS
from flow_control.taskc.combo24_gpu import ComboHead
from flow_control.taskc.long_native import SLOT
from flow_control.taskc.long_rl import TICKS

MAX_FLOW = 1.43
GRID = np.linspace(-1., 1., 17)
HOLD = 16
TAIL = 8
WIDTHS = (1, 2, 3, 4, 5, 7, 10, HOLD)
MIDDLE = len(GRID) // 2


def catalogue(slate):
    """Off, all 24 single-port routes, original fixed two-port routes."""
    pairs = [i for i, group in enumerate(slate["groups"]) if group in ("same", "mixed")]
    commands = np.concatenate((np.zeros((1,24)), MAX_FLOW*np.eye(24), np.asarray(slate["commands"])[pairs]))
    labels = ["off", *(f"J{i:02d}" for i in range(1,25)), *(slate["labels"][i] for i in pairs)]
    groups = ["off", *(["single"]*24), *(slate["groups"][i] for i in pairs)]
    return dict(commands=commands.tolist(), labels=labels, groups=groups)


def profiles(catalogue_commands):
    """Assign each primitive and level to one profile; a pair also has its joint residual."""
    commands = [np.zeros(24)]
    ids = np.zeros((len(catalogue_commands), len(GRID)), dtype=np.int32)
    for route in range(1,25):
        for i, value in enumerate(GRID):
            if i != MIDDLE:
                ids[route,i] = len(commands)
                commands.append(value*catalogue_commands[route])
    for route in range(25,len(catalogue_commands)):
        ids[route,:] = len(commands)
        commands.append(catalogue_commands[route])
    return np.stack(commands), ids


def atoms(catalogue_commands):
    indices = np.zeros((len(catalogue_commands),3), dtype=np.int32)
    levels = np.zeros_like(indices, dtype=np.float32)
    for route, row in enumerate(catalogue_commands):
        cols = np.flatnonzero(row)
        indices[route,:len(cols)] = cols+1
        levels[route,:len(cols)] = row[cols]/MAX_FLOW
        if len(cols)==2:
            indices[route,2] = route
            levels[route,2] = 1.
    return indices, levels


_prediction = None
_commands = None


def _init(bank, commands, device):
    global _prediction, _commands
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    anchor, heads, _ = load_bundle(Path(bank), [MODELS[0]])
    head = heads[MODELS[0]]
    operator = ComboHead(head,device) if device != "cpu" else None

    def branch(u):
        context = deep.context(anchor,u)
        wide = (deep.evaluate_head(head, context.zone, context.force, context.gate, context.base)
                if operator is None else operator.predict_context(context))
        return wide, context.base

    def predict(command, width):
        u = np.zeros(((width+TAIL)*SLOT,24))
        u[:width*SLOT] = command
        if command.min()<0<command.max():
            positive, _ = branch(np.maximum(u,0.))
            negative, _ = branch(np.minimum(u,0.))
            return positive+negative, anchor.predict(u)[0]
        return branch(u)

    _prediction = predict
    _commands = commands


def _row(index):
    q = _commands[index]
    releases = np.empty((2,len(WIDTHS),TAIL,TICKS,6), dtype=np.float32)
    for i,width in enumerate(WIDTHS):
        wave = np.stack(_prediction(q,width)).reshape(2,width+TAIL,TICKS,SLOT//TICKS,6).mean(3)
        releases[:,i] = wave[:,width:]
    steady = wave[:,width-1,-1][:,None,None,:]
    hold = np.concatenate((wave[:,:width], np.repeat(steady,TICKS,axis=2)),axis=1)
    return index, hold.astype(np.float32), releases


def build(model_dir, commands, workers, devices, progress):
    commands = np.asarray(commands,dtype=np.float64)
    grid, profile_map = profiles(commands)
    holds = np.zeros((2,len(grid),HOLD+1,TICKS,6),dtype=np.float32)
    widths = np.zeros((2,len(grid),len(WIDTHS),TAIL,TICKS,6),dtype=np.float32)
    pools = []
    started = time.monotonic()
    try:
        for i,device in enumerate(devices):
            count = workers//len(devices) + (i<workers%len(devices))
            pools.append(ProcessPoolExecutor(count,mp_context=mp.get_context("spawn"),
                                             initializer=_init,initargs=(model_dir,grid,device)))
        jobs = [pools[i%len(pools)].submit(_row,i) for i in range(1,len(grid))]
        for done,job in enumerate(as_completed(jobs),1):
            index,on,release = job.result()
            holds[:,index] = on
            widths[:,index] = release
            if done%24==0 or done==len(jobs):
                progress(done,len(jobs))
    finally:
        for pool in pools:
            pool.shutdown(wait=True,cancel_futures=True)
    atom_ids, atom_levels = atoms(commands)
    for route in range(25,len(commands)):
        col = np.rint(MIDDLE*(atom_levels[route,:2]+1)).astype(int)
        single_ids = profile_map[atom_ids[route,:2],col]
        pair_id = profile_map[route,0]
        holds[:,pair_id] -= holds[:,single_ids].sum(1)
        widths[:,pair_id] -= widths[:,single_ids].sum(1)
    dense = np.empty((2,len(grid),HOLD,TAIL,TICKS,6),dtype=np.float32)
    for i,width in enumerate(range(1,HOLD+1)):
        hi = int(np.searchsorted(WIDTHS,width))
        low = max(0,hi-1)
        t = (width-WIDTHS[low])/max(1,WIDTHS[hi]-WIDTHS[low])
        dense[:,:,i] = (1-t)*widths[:,:,low] + t*widths[:,:,hi]
    anchor, _, _ = load_bundle(Path(model_dir), [])
    release = anchor.memory.release_logit.sigmoid().detach().double().numpy().repeat(2)
    dt = local.SOLVER_DT * (SLOT//TICKS)
    delayed_factor = (-np.expm1(-dt*(np.arange(TAIL*TICKS)+.55)/local.LATE_DECAY_S)).reshape(TAIL,TICKS,1)
    attenuation = (1-delayed_factor*release).astype(np.float32)
    if not all(np.isfinite(a).all() for a in (holds,dense,attenuation)):
        raise ValueError("代理核包含非有限值")
    data = {m:(holds[i],dense[i]) for i,m in enumerate(MODELS)}
    info = dict(profiles=len(grid)-1, native_probes=(len(grid)-1)*len(WIDTHS), seconds=time.monotonic()-started,
                hold_slots=HOLD, release_slots=TAIL, flow_grid_kg_s=(GRID*MAX_FLOW).tolist(),
                duration_knots_slots=WIDTHS, model="continued single-port profiles plus concurrent fixed-pair residuals and width-aware release")
    return data, profile_map, attenuation, info


class Response:
    def __init__(self, xp, commands, on, release, profile_map, attenuation):
        self.xp = xp
        self.on, self.release = xp.asarray(on), xp.asarray(release)
        self.attenuation = xp.asarray(attenuation)
        self.profiles = xp.asarray(profile_map)
        indices, levels = atoms(np.asarray(commands))
        self.atoms, self.levels = xp.asarray(indices), xp.asarray(levels)

    def reset(self, batch):
        xp = self.xp
        self.previous = xp.zeros((batch,3),dtype=xp.int32)
        self.level = xp.zeros((batch,3),dtype=xp.float32)
        self.age = xp.zeros_like(self.previous)
        self.is_late = xp.zeros_like(self.previous,dtype=bool)
        self.pending = xp.zeros((batch,TAIL,TICKS,6),dtype=xp.float32)

    def _bins(self, atom, level):
        pos = (level+1)*MIDDLE
        low = pos.astype(self.xp.int32)
        high = self.xp.minimum(low+1,2*MIDDLE)
        return self.profiles[atom,low], self.profiles[atom,high], pos-low.astype(pos.dtype)

    def step(self, route, amplitude, step):
        xp = self.xp
        atom = self.atoms[route].copy()
        levels = self.levels[route].copy()
        is_single = (route>0) & (route<=24)
        levels[:,0] = xp.where(is_single,amplitude,levels[:,0])
        atom *= levels!=0
        keep = ((atom[:,:,None]==self.previous[:,None,:]) &
                (levels[:,:,None]==self.level[:,None,:]) & (atom[:,:,None]!=0))
        age = (keep*self.age[:,None,:]).sum(2,dtype=xp.int32)
        retained_late = (keep & self.is_late[:,None,:]).any(2)
        this_late = xp.where(age==0,step>0,retained_late)
        if step>0:
            lo,hi,f = self._bins(self.previous,self.level)
            stop = (self.previous!=0) & ~keep.any(1)
            width = xp.clip(self.age-1,0,HOLD-1)
            first = self.release[lo,width]
            release = first + f[:,:,None,None,None]*(self.release[hi,width]-first)
            delayed = xp.where(self.is_late[:,:,None,None,None],self.attenuation,1.)
            self.pending += (release*delayed*stop[:,:,None,None,None]).sum(1)
        lo,hi,f = self._bins(atom,levels)
        index = xp.minimum(age,HOLD)
        first = self.on[lo,index]
        wave = (first + f[:,:,None,None]*(self.on[hi,index]-first)).sum(1) + self.pending[:,0]
        self.pending = xp.roll(self.pending,-1,axis=1)
        self.pending[:,-1].fill(0)
        self.previous,self.level,self.age,self.is_late = atom,levels,age+1,this_late
        return wave

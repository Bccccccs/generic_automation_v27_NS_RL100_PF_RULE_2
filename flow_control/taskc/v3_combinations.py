"""Training-grounded signed single/pair catalog and masked causal v3 exploration."""
import csv
import ctypes
from functools import lru_cache
from itertools import combinations,product
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from flow_control.cli import taskb_v3 as v3
from flow_control.rom.taskb_ssnn_damped import CommandSegments
from .v3_rms import FrozenV3,RMSEpisode,catalog,command_path,force_metrics,STEPS
from .rl_trial import sha256,write_json
from .metrics import JETS

SOFTWARE_TOL_N=.01


def build_catalog(bundle):
    frozen=json.loads((Path(bundle)/"freeze_manifest.json").read_text())
    source=Path(frozen["dataset"]["dataset_manifest"]["path"]).parent
    rows={row["case_id"]:row for row in csv.DictReader((source/"dataset_manifest.csv").open())}
    seen={}
    source_hashes={}
    for case in frozen["dataset"]["participation"]["fit"]:
        row=rows[case["case_id"]]
        if row["split"]!="train":
            raise ValueError("Catalog may use original fit training only")
        path=source/row["npz_native"]
        expected=frozen["dataset"]["inputs"][str(path)]
        if sha256(path)!=expected or path.parent!=source/"train":
            raise ValueError("Training command fingerprint mismatch")
        source_hashes[str(path)]=expected
        with np.load(path,allow_pickle=False) as payload:
            values=np.unique(payload["u_cmd_kg_s"],axis=0)
        for value in values:
            key=tuple(int(q) for q in np.rint(value/.715))
            if np.max(abs(value-np.array(key)*.715))>1e-8:
                raise ValueError("Unexpected amplitude lattice")
            seen.setdefault(key,[]).append(case["case_id"])
    singles={key for key in seen if np.count_nonzero(key)==1}
    levels=[sorted({key[j] for key in seen if key[j]}) for j in range(6)]
    admitted={key for key in seen if np.count_nonzero(key)<=2 and sum(abs(q) for q in key)<=4}
    for j,values in enumerate(levels):
        for value in values:
            key=[0]*6
            key[j]=value
            admitted.add(tuple(key))
    for i,j in combinations(range(6),2):
        for a,b in product(levels[i],levels[j]):
            if abs(a)+abs(b)>4:
                continue
            # Keep opposite-sign proposals within low/medium marginal amplitudes.
            if a*b<0 and max(abs(a),abs(b))>2:
                continue
            key=[0]*6
            key[i],key[j]=a,b
            admitted.add(tuple(key))
    legacy=[tuple(int(v) for v in np.rint(a/.715)) for a in catalog()[0]]
    keys=legacy+sorted(admitted-set(legacy),key=lambda x:(np.count_nonzero(x),x))
    records=[]
    for index,key in enumerate(keys):
        active=[j for j,q in enumerate(key) if q]
        mixed=any(q>0 for q in key) and any(q<0 for q in key)
        label="off" if not active else "_".join(f"J{JETS[j]:02d}{key[j]*.715:+g}" for j in active)
        records.append(dict(id=index,units=list(key),flow_kg_s=np.round(np.array(key)*.715,6).tolist(),
            label=label,absolute_mass_units=sum(abs(q) for q in key),
            kind="off" if not active else "single" if len(active)==1 else "mixed_pair" if mixed else "same_sign_pair",
            exact_training_vector=key in seen,training_cases=seen.get(key,[]),
            scope="observed joint command vector" if key in seen else "proxy command built from training-observed marginal amplitudes",
            temporal_scope="width/order/phase still need separate history support check"))
    return dict(records=records,source_hashes=source_hashes,
        rules=dict(max_active=2,instantaneous_abs_flow_max_kg_s=2.86,mass_budget_kg=.286,
                   opposite_sign_each_port_max_kg_s=1.43,slots=4,slot_s=.05,recovery_s=.3),
        independent_initial_states=1,sealed_read=False)


class ComboV3(FrozenV3):
    require_exact_action_support=False

    def __init__(self,bundle,out,spec):
        self.spec=spec
        super().__init__(bundle,out)
        self.cost_units=np.array([r["absolute_mass_units"] for r in spec["records"]],int)

    def action_catalog(self):
        return (np.array([r["flow_kg_s"] for r in self.spec["records"]]),
                [r["label"] for r in self.spec["records"]])

    def _accelerator(self):
        path=Path(__file__).with_name("v3_combo_native.cpp")
        lib=self.out/"combo_native.so"
        subprocess.run(["g++","-O3","-ffp-contract=off","-std=c++17","-fPIC","-shared",
                        str(path),"-o",str(lib)],check=True,capture_output=True)
        self.library=ctypes.CDLL(str(lib))
        self.native=self.library.point_rollout
        self.native.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*14
        self.native.restype=None
        self.noise_native=self.library.noise_rollout
        self.noise_native.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*8
        self.noise_native.restype=None
        primitive=np.zeros((13,6))
        for j in range(6):
            primitive[2*j+1,j]=-.715
            primitive[2*j+2,j]=.715
        mapped=v3.flow.command_flow(primitive,self.mapping)
        normalized=(mapped/np.array(self.mapping["input_scale_kg_s"])).astype(np.float32)
        self.basis=np.zeros((4,13,5000,96),np.float32)
        with torch.inference_mode():
            for slot in range(4):
                for action in range(1,13):
                    commands=np.zeros((5000,6),np.float32)
                    commands[slot*500:(slot+1)*500]=normalized[action]
                    features=self.base.features(CommandSegments.from_commands(commands))
                    self.basis[slot,action]=torch.nn.functional.linear(features,self.base.hidden.weight).numpy()
            rate=.015+.485*self.base.base.step_logits.sigmoid()
            step=-(torch.log1p(-rate)*self.base.base.dt_ratio).expm1()
        indices=np.zeros((len(self.actions),2),np.int32)
        coefficients=np.zeros((len(self.actions),2),np.float32)
        for action,row in enumerate(self.spec["records"]):
            for term,j in enumerate(np.flatnonzero(row["units"])):
                value=row["units"][j]
                indices[action,term]=2*j+(1 if value<0 else 2)
                coefficients[action,term]=abs(value)
        self.scale=np.array(self.mapping["output_scale_n"],np.float64)
        weights=self.base.state_dict()
        self.args=[(self.actual/np.array(self.mapping["input_scale_kg_s"])).astype(np.float32),
                   self.basis,indices,coefficients,weights["base.hidden.weight"].numpy(),
                   weights["base.hidden.bias"].numpy(),weights["base.transition.weight"].numpy(),
                   weights["base.readout.weight"].numpy(),step.numpy(),weights["hidden.bias"].numpy(),
                   weights["readout.weight"].numpy(),self.scale]
        self.args=[np.ascontiguousarray(a) for a in self.args]
        write_json(self.out/"accelerator.json",dict(source_sha256=sha256(path),
            library_sha256=sha256(lib),primitive_projection_count=48,actions=len(self.actions),
            scope="linear memory preactivation superposition; nonlinear state and tanh retained",
            software_tolerance_N=SOFTWARE_TOL_N))

    def point(self,sequence,n=5000):
        seq=tuple(int(a) for a in sequence)
        if len(seq)!=4 or min(seq)<0 or max(seq)>=len(self.actions) or not 1<=n<=5000:
            raise ValueError("Invalid expanded sequence")
        return self._point_cached(seq,n)

    @lru_cache(maxsize=256)
    def _point_cached(self,sequence,n):
        seq=np.ascontiguousarray(sequence,np.int64)
        result=np.empty((n,6),np.float32)
        arrays=[seq,*self.args,result]
        self.native(n,*(ctypes.c_void_p(a.ctypes.data) for a in arrays))
        result=result.astype(np.float64)
        result.flags.writeable=False
        return result

    @lru_cache(maxsize=128)
    def _noise_parameters(self,sequence,n):
        command=command_path(sequence,self.actions,n)
        x,gate=v3.command_inputs(command,self.mapping)
        with torch.inference_mode():
            q,local=self.head.innovation(torch.from_numpy(x)[None],torch.from_numpy(gate)[None])
            rho,phase=[p.numpy() for p in self.head.poles()]
        q,local=q[0].numpy(),local[0].numpy()
        return [np.ascontiguousarray(a) for a in (np.sqrt(q*(1-rho**2)),np.sqrt(local),
            rho*np.cos(phase),rho*np.sin(phase),self.head.loading.detach().numpy().T)]

    def trajectory(self,sequence,seed=None,n=5000):
        mean=self.point(sequence,n)
        if seed is None:
            return self.reference[:n]+mean
        parameters=self._noise_parameters(tuple(int(a) for a in sequence),n)
        local=np.random.default_rng(np.random.SeedSequence([int(seed),1])).standard_normal((n,1,6),dtype=np.float32)
        shared=np.random.default_rng(np.random.SeedSequence([int(seed),0])).standard_normal((n,1,3,2),dtype=np.float32)
        residual=np.empty((n,6),np.float32)
        arrays=[*parameters,local,shared,residual]
        self.noise_native(n,*(ctypes.c_void_p(a.ctypes.data) for a in arrays))
        delta=residual*np.asarray(self.frozen["output_scale_n"],np.float32)+mean.astype(np.float32)
        return self.reference[:n]+delta

    def prepare_gpu(self):
        sys.path.insert(0,"/tmp/taskb_v3_20261125_cupy")
        import cupy as cp
        cp.cuda.Device(0).use()
        self.cp=cp
        self.kernel=cp.RawKernel(Path(__file__).with_name("v3_combo_search.cu").read_text(),
                                 "evaluate_combo",options=("--fmad=false",))
        inp,basis,index,coeff,hw,hb,tw,br,step,cb,cr,scale=self.args
        self.gpu_arrays=[cp.asarray(a) for a in (
            inp,basis,index,coeff,hw,hb,tw,(br.astype(float)*scale[:,None]).sum(0),
            step,cb,(cr.astype(float)*scale[:,None]).sum(0),self.reference.sum(1))]

    def score_sequences(self,sequences):
        if not hasattr(self,"kernel"):
            self.prepare_gpu()
        sequences=np.array(sequences,np.int64)
        if sequences.ndim!=2 or sequences.shape[1]!=4:
            raise ValueError("Expected four-slot strings")
        if np.any(self.cost_units[sequences].sum(1)>8):
            raise ValueError("Optimizer proposed illegal mass")
        scores=np.empty((len(sequences),2))
        for begin in range(0,len(sequences),128):
            block=sequences[begin:begin+128]
            target=self.cp.empty((len(block),2),self.cp.float64)
            self.kernel((len(block),),(128,),(np.int32(len(block)),self.cp.asarray(block),*self.gpu_arrays,target))
            scores[begin:begin+len(block)]=self.cp.asnumpy(target)
        return scores


class ComboEpisode(RMSEpisode):
    def __init__(self,model,seed=None):
        super().__init__(model,seed)
        self.used_units=0

    def legal_mask(self):
        if len(self.selected)==4:
            mask=np.zeros(len(self.model.actions),bool)
            mask[0]=True
            return mask
        return self.model.cost_units<=8-self.used_units

    def step(self,action):
        if type(action) not in (int,np.int64) or not 0<=action<len(self.model.actions):
            raise ValueError("Unknown expanded action")
        if len(self.selected)>=4 or not self.legal_mask()[action]:
            raise ValueError("Expanded action exceeds remaining mass or episode ended")
        self.selected.append(int(action))
        self.used_units+=int(self.model.cost_units[action])
        self.gas=self.used_units*.03575
        n=5000 if len(self.selected)==4 else len(self.selected)*500
        sequence=self.selected+[0]*(4-len(self.selected))
        self.forces=self.model.trajectory(sequence,self.seed,n)
        _,off=force_metrics(self.model.reference[:n])
        _,rms=force_metrics(self.forces)
        phi=float((off-rms)/off)
        reward=phi-self.phi
        self.phi=phi
        self.return_sum+=reward
        return self.observation(),reward,len(self.selected)==4


def run_combo(model,policy,seed=None,ablate=False):
    episode=ComboEpisode(model,seed)
    for slot in range(4):
        obs=episode.observation()
        if ablate:
            obs[:1050]=0
        action=int(policy(obs,slot,episode.legal_mask()))
        episode.step(action)
    return episode


def combo_network(count):
    return torch.nn.Sequential(torch.nn.Linear(1058,64),torch.nn.ReLU(),
                               torch.nn.Linear(64,64),torch.nn.ReLU(),torch.nn.Linear(64,count))


def masked_greedy(net):
    def select(obs,slot,mask):
        with torch.inference_mode():
            values=net(torch.from_numpy(obs))
            values=values.masked_fill(~torch.from_numpy(mask),-torch.inf)
            return int(values.argmax().item())
    return select

"""Frozen v3 single-jet environment, RMS-only control and exact finite catalog."""
import ctypes
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from flow_control.cli import taskb_v3 as v3
from flow_control.rom import taskb_v3_residual as residual
from flow_control.rom.taskb_ssnn_damped import CommandSegments
from .rl_trial import sha256, write_json
from .metrics import JETS, FORCES

FREEZE_SHA = "e0e56af46a2bf4456a7f3200d2231b224b4576cde50f9c1087be8e2a8a10602d"
STEPS, SLOT_STEPS, SLOTS, DT = 5000, 500, 4, .0001
NUMERICAL_TOL_N = .002


def catalog():
    values = [np.zeros(6)]
    labels = ["off"]
    for j, (jet, magnitude) in enumerate(zip(JETS, (1.43, .715, 1.43, 1.43, .715, 1.43))):
        for sign in (-1, 1):
            flow = np.zeros(6)
            flow[j] = magnitude * sign
            values.append(flow)
            labels.append(f"J{jet:02d}_{magnitude*sign:+g}")
    return np.array(values), labels


def sequence_id(sequence):
    return sum(int(a) * 13**(3 - i) for i, a in enumerate(sequence))


def command_path(sequence, actions=None, n=STEPS):
    actions = catalog()[0] if actions is None else actions
    result = np.zeros((STEPS, 6))
    for slot, action in enumerate(sequence):
        result[slot*SLOT_STEPS:(slot+1)*SLOT_STEPS] = actions[action]
    return result[:n]


def force_metrics(forces):
    total = np.asarray(forces, dtype=np.float64).sum(-1)
    mean = total.mean(-1)
    rms = np.sqrt(((total - np.expand_dims(mean, -1))**2).mean(-1))
    return mean, rms


class FrozenV3:
    require_exact_action_support = True

    def action_catalog(self):
        return catalog()

    def __init__(self, bundle, out):
        self.bundle, self.out = Path(bundle), Path(out)
        frozen_path = self.bundle / "freeze_manifest.json"
        if sha256(frozen_path) != FREEZE_SHA:
            raise ValueError("Expected the specified 2026-11-25 frozen v3")
        self.frozen = json.loads(frozen_path.read_text())
        f = self.frozen
        self.mapping = json.loads((self.bundle/"preprocessing.json").read_text())
        if np.count_nonzero(self.mapping["flow_retention"]):
            raise ValueError("Native accelerator requires this frozen zero-retention flow map")
        for name in (f["backbone_weights"], "preprocessing.json", "off_reference.csv",
                     f["candidates"][f["champion"]]["weights"]):
            if sha256(self.bundle/name) != f["files"][name]:
                raise ValueError(f"Frozen file mismatch: {name}")
        self.base = v3.load_backbone(self.bundle/f["backbone_weights"])
        if self.base.base.size != 16 or self.base.hidden.out_features != 96:
            raise ValueError("Unexpected frozen network shape")
        self.head = residual.ResidualHead(f["candidates"][f["champion"]]["arm"])
        self.head.load_state_dict(torch.load(self.bundle/f["candidates"][f["champion"]]["weights"],
                                             map_location="cpu", weights_only=True))
        self.head.requires_grad_(False)
        self.head.eval()
        self.actions, self.labels = self.action_catalog()
        self.actual = v3.flow.command_flow(self.actions, self.mapping)
        self.reference = v3.data.read_reference(self.bundle/"off_reference.csv", DT)[:STEPS]
        if len(self.reference) != STEPS:
            raise ValueError("Reference coverage insufficient")
        self.off_mean, self.off_rms = map(float, force_metrics(self.reference))
        self._scales_and_support()
        self._accelerator()

    def _scales_and_support(self):
        f = self.frozen
        source = Path(f["dataset"]["dataset_manifest"]["path"]).parent
        sums, squares, count, support, inputs = np.zeros(6), np.zeros(6), 0, {}, {}
        import csv
        rows = {r["case_id"]: r for r in csv.DictReader((source/"dataset_manifest.csv").open())}
        for case in f["dataset"]["participation"]["fit"]:
            row = rows[case["case_id"]]
            if row["split"] != "train":
                raise ValueError("Non-training participant")
            path = source/row["npz_native"]
            expected = f["dataset"]["inputs"][str(path)]
            if sha256(path) != expected or path.parent != source/"train":
                raise ValueError("Training payload mismatch")
            inputs[str(path)] = expected
            with np.load(path, allow_pickle=False) as payload:
                force = payload["fz_n"][payload["loss_mask"]].astype(float)
                values = np.unique(payload["u_cmd_kg_s"], axis=0)
            count += len(force)
            sums += force.sum(0)
            squares += (force**2).sum(0)
            for i, action in enumerate(self.actions[1:], 1):
                if np.any(np.all(np.isclose(values, action, rtol=0, atol=1e-12), axis=1)):
                    support.setdefault(i, []).append(case["case_id"])
        if self.require_exact_action_support and len(support) != len(self.actions)-1:
            raise ValueError("Each signed amplitude must have training support")
        self.force_mean = sums/count
        self.force_scale = np.sqrt(squares/count-self.force_mean**2)
        if np.any(self.force_scale <= 0):
            raise ValueError("Degenerate observation scale")
        write_json(self.out/"data_contract.json", dict(
            model_freeze_sha256=FREEZE_SHA, training_inputs=inputs, training_rows=count,
            force_mean_N=self.force_mean.tolist(), force_scale_N=self.force_scale.tolist(),
            support=support, actions=self.actions.tolist(), labels=self.labels,
            time_start_s=.6, end_s=1.1, dt_s=DT, steps=STEPS, terminal_off_steps=3000,
            reference_sha256=sha256(self.bundle/"off_reference.csv"),
            independent_physical_initial_states=1, observation="last150 causal 1ms force bins and masks, previous flow, clock and remaining mass",
            sealed_read=False, rl_ready=False, cfd_replacement_accepted=False))

    def _accelerator(self):
        begin = time.monotonic()
        lib = self.out/"native.so"
        source = Path(__file__).with_name("v3_native.cpp")
        if not lib.exists():
            subprocess.run(["g++", "-O3", "-ffp-contract=off", "-std=c++17", "-fPIC",
                            "-shared", str(source), "-o", str(lib)], check=True, capture_output=True)
        self.native = ctypes.CDLL(str(lib)).point_rollout
        self.native.argtypes = [ctypes.c_int]+[ctypes.c_void_p]*12
        self.native.restype = None
        self.basis = np.zeros((4, 13, STEPS, 96), dtype=np.float32)
        normalized = (self.actual/np.asarray(self.mapping["input_scale_kg_s"])).astype(np.float32)
        with torch.inference_mode():
            for slot in range(4):
                for a in range(1,13):
                    command = np.zeros((STEPS,6), np.float32)
                    command[slot*500:(slot+1)*500] = normalized[a]
                    features = self.base.features(CommandSegments.from_commands(command))
                    projected = torch.nn.functional.linear(features, self.base.hidden.weight)
                    self.basis[slot,a] = projected.numpy()
            step = .015+.485*self.base.base.step_logits.sigmoid()
            step = -(torch.log1p(-step)*self.base.base.dt_ratio).expm1()
        state = self.base.state_dict()
        self.scale = np.array(self.mapping["output_scale_n"], dtype=np.float64)
        self.args = [normalized, self.basis, state["base.hidden.weight"].numpy(),
                     state["base.hidden.bias"].numpy(), state["base.transition.weight"].numpy(),
                     state["base.readout.weight"].numpy(), step.numpy(),
                     state["hidden.bias"].numpy(), state["readout.weight"].numpy(), self.scale]
        self.args = [np.ascontiguousarray(a) for a in self.args]
        write_json(self.out/"accelerator.json", dict(
            compiler="g++ -O3 -ffp-contract=off", source_sha256=sha256(source),
            library_sha256=sha256(lib), basis_sha256=__import__("hashlib").sha256(self.basis.tobytes()).hexdigest(),
            basis_kind="linear preactivation features only; nonlinear recurrent state and tanh retained",
            elapsed_s=time.monotonic()-begin))

    def point(self, sequence, n=STEPS):
        seq = np.ascontiguousarray(sequence, dtype=np.int64)
        if seq.shape != (4,) or np.any((seq<0)|(seq>=13)) or not 1 <= n <= STEPS:
            raise ValueError("Invalid sequence or native length")
        output = np.empty((n,6), np.float32)
        arrays = [seq,*self.args,output]
        self.native(n, *(ctypes.c_void_p(a.ctypes.data) for a in arrays))
        return output.astype(np.float64)

    def trajectory(self, sequence, seed=None, n=STEPS):
        mean = self.point(sequence,n)
        if seed is None:
            return self.reference[:n]+mean
        x, gate = v3.command_inputs(command_path(sequence,self.actions,n=n), self.mapping)
        noise = residual.draw(self.head,None,x,gate,seed=int(seed),particles=1)[0]
        delta = noise*np.asarray(self.frozen["output_scale_n"],np.float32)+mean.astype(np.float32)
        return self.reference[:n]+delta

    def native_reference(self, sequence, seed=61118):
        return v3.probability(self.bundle,self.frozen,self.frozen["champion"],command_path(sequence,self.actions),seed)

    def enumerate_gpu(self, out, wall_s=900):
        sys.path.insert(0,"/tmp/taskb_v3_20261125_cupy")
        import cupy as cp
        started = time.monotonic()
        cp.cuda.Device(0).use()
        sequences = np.array(list(product(range(13),repeat=4)),np.int64)
        src = Path(__file__).with_name("v3_enumerate.cu")
        kernel = cp.RawKernel(src.read_text(),"enumerate_v3",options=("--fmad=false",))
        inputs,basis,hw,hb,tw,br,step,cb,cr,scale = self.args
        bsum = (br.astype(float)*scale[:,None]).sum(0)
        csum = (cr.astype(float)*scale[:,None]).sum(0)
        arrays = [cp.asarray(a) for a in (inputs,basis,hw,hb,tw,bsum,step,cb,csum,
                                          self.reference.sum(1))]
        metrics = np.empty((len(sequences),2))
        completed=0
        for start in range(0,len(sequences),128):
            if time.monotonic()-started>wall_s:
                np.savez_compressed(out/"enumeration_partial.npz",sequences=sequences[:completed],metrics=metrics[:completed])
                raise TimeoutError("Enumeration budget reached with partial evidence")
            block = sequences[start:start+128]
            result = cp.empty((len(block),2),cp.float64)
            kernel((len(block),),(128,),(np.int32(len(block)),cp.asarray(block),*arrays,result))
            metrics[start:start+len(block)] = cp.asnumpy(result)
            completed=start+len(block)
            if start%4096==0:
                print("Enumerated",completed,"/",len(sequences),flush=True)
                write_json(out/"enumeration_state.json",dict(completed=completed,total=len(sequences),
                                                            elapsed_s=time.monotonic()-started))
        mass=np.abs(self.actions[sequences]).sum((1,2))*.05
        if np.any(mass>.286+1e-12):
            raise ValueError("Enumeration contains invalid mass")
        np.savez_compressed(out/"enumeration.npz",sequences=sequences,mean_N=metrics[:,0],
                            rms_N=metrics[:,1],command_mass_kg=mass)
        best=int(np.argmin(metrics[:,1]))
        write_json(out/"enumeration_summary.json",dict(
            completed=len(sequences),elapsed_s=time.monotonic()-started,backend="CuPy CUDA GPU0",
            device=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
            scope="exact finite catalog on deterministic expectation curve; independent particle reevaluation required",
            best_id=best,best_sequence=sequences[best].tolist(),mean_N=float(metrics[best,0]),
            rms_N=float(metrics[best,1]),G=float((self.off_rms-metrics[best,1])/self.off_rms),
            kernel_sha256=sha256(src),cupy=cp.__version__))
        return sequences,metrics


class RMSEpisode:
    def __init__(self, model, seed=None):
        self.model,self.seed=model,seed
        self.selected=[]
        self.forces=np.empty((0,6))
        self.phi=0.
        self.return_sum=0.
        self.gas=0.

    def observation(self):
        bins=np.zeros((150,6),np.float32)
        valid=np.zeros(150,np.float32)
        if len(self.forces):
            history=self.forces[-1500:].reshape(-1,10,6).mean(1)
            bins[-len(history):]=(history-self.model.force_mean)/self.model.force_scale
            valid[-len(history):]=1
        previous=np.zeros(6) if not self.selected or len(self.selected)==4 else self.model.actions[self.selected[-1]]
        return np.concatenate((bins.ravel(),valid,previous/1.43,
                               [len(self.forces)/STEPS,1-self.gas/.286])).astype(np.float32)

    def step(self, action):
        if type(action) not in (int,np.int64) or not 0<=action<13 or len(self.selected)>=4:
            raise ValueError("Invalid action or completed episode")
        mass=np.abs(self.model.actions[action]).sum()*.05
        if self.gas+mass>.286+1e-12:
            raise ValueError("Absolute command mass budget exceeded")
        self.selected.append(int(action))
        self.gas+=mass
        n=STEPS if len(self.selected)==4 else len(self.selected)*500
        seq=self.selected+[0]*(4-len(self.selected))
        self.forces=self.model.trajectory(seq,self.seed,n)
        _,off_rms=force_metrics(self.model.reference[:n])
        _,rms=force_metrics(self.forces)
        if off_rms<=0:
            raise ValueError("Degenerate paired reference prefix")
        phi=float((off_rms-rms)/off_rms)
        reward=phi-self.phi
        self.phi=phi
        self.return_sum+=reward
        return self.observation(),reward,len(self.selected)==4

    def report(self):
        mean,rms=force_metrics(self.forces)
        return dict(actions=self.selected,seed=self.seed,mean_N=float(mean),rms_N=float(rms),
                    G=float((self.model.off_rms-rms)/self.model.off_rms),return_sum=self.return_sum,
                    command_mass_kg=self.gas,complete=len(self.selected)==4)


def run_policy(model,policy,seed=None,history_mode="feedback"):
    episode=RMSEpisode(model,seed)
    observation=episode.observation()
    for slot in range(4):
        if history_mode=="clock_only":
            observation[:1050]=0
        action=int(policy(observation,slot))
        observation,_,_=episode.step(action)
    return episode


def network(size=1058):
    return torch.nn.Sequential(torch.nn.Linear(size,64),torch.nn.ReLU(),
                               torch.nn.Linear(64,64),torch.nn.ReLU(),torch.nn.Linear(64,13))

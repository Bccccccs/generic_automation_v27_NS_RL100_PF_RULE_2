"""Three-seed RMS-only Double DQN and paired finite-catalog controls."""
from collections import deque
import json
from pathlib import Path
import time

import numpy as np
import torch

from .rl_trial import write_json, sha256
from .v3_rms import (FrozenV3, RMSEpisode, run_policy, network, command_path, force_metrics,
                     sequence_id, NUMERICAL_TOL_N, DT)

SEEDS=(17,29,43)
SELECTION=tuple(range(72000,72016))
DIAGNOSTIC=tuple(range(73000,73064))


def greedy(net):
    def action(obs,slot):
        with torch.inference_mode():
            return int(net(torch.from_numpy(obs)).argmax().item())
    return action


def evaluate(model,policy,seeds=SELECTION,history_mode="feedback"):
    records=[run_policy(model,policy,seed,history_mode).report() for seed in seeds]
    return dict(G=float(np.mean([r["G"] for r in records])),episodes=records)


def innovation(seed,episode):
    return int(np.random.SeedSequence([seed,episode,20261125]).generate_state(1)[0])


def preflight(model,out):
    begin=time.monotonic()
    sequences=[(0,0,0,0),(6,6,2,2),(7,7,8,8)]
    sequences += [(a,0,0,0) for a in range(1,13)]
    rng=np.random.default_rng(5525)
    sequences += [tuple(row) for row in rng.integers(0,13,(4,4))]
    records=[]
    for index,seq in enumerate(sequences):
        command=command_path(seq)
        expected=model.base
        from flow_control.cli import taskb_ssnn as cli
        point=cli.predict("ssnn",expected,model.mapping,command)
        actual=model.point(seq)
        error=float(np.max(abs(point-actual)))
        record=dict(actions=[int(a) for a in seq],point_max_error_N=error)
        if error>NUMERICAL_TOL_N:
            write_json(out/"preflight_failure.json",record)
            raise ValueError(f"Native point differs from frozen replay: {error}")
        if index<3:
            mean,particles=model.native_reference(seq)
            x,gate=__import__("flow_control.cli.taskb_v3",fromlist=["command_inputs"]).command_inputs(command,model.mapping)
            from flow_control.rom import taskb_v3_residual as residual
            noise=residual.draw(model.head,None,x,gate,seed=61118,particles=1)[0]
            target=model.reference+(noise*np.array(model.frozen["output_scale_n"],np.float32)+mean.astype(np.float32))
            episode=run_policy(model,lambda obs,slot:int(seq[slot]),61118)
            record["step_full_max_error_N"]=float(abs(episode.forces-target).max())
            record["return_identity_error"]=abs(episode.return_sum-episode.report()["G"])
            if record["step_full_max_error_N"]>NUMERICAL_TOL_N or record["return_identity_error"]>1e-12:
                raise ValueError("Slot/full or return identity failed")
            for n in (500,1000,1500):
                short=model.trajectory(seq,61118,n)
                prefix=float(abs(short-target[:n]).max())
                record[f"prefix_{n}_max_error_N"]=prefix
                if prefix>NUMERICAL_TOL_N:
                    raise ValueError("Prefix future leakage or numeric mismatch")
            np.savez_compressed(out/f"preflight_{index}.npz",physical_time=.6+DT*np.arange(1,5001),
                                commands=command,forces=episode.forces,canonical_forces=target)
            if index==0 and (np.count_nonzero(mean) or np.count_nonzero(particles)):
                raise ValueError("All-off invariant failed")
        records.append(record)
    write_json(out/"preflight.json",dict(status="PASSED",tolerance_N=NUMERICAL_TOL_N,
                                        elapsed_s=time.monotonic()-begin,records=records))


def train_seed(model,seed,out,episodes=100,wall_s=120):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    net=network()
    initial={k:v.clone() for k,v in net.state_dict().items()}
    torch.save(initial,out/"initial.pt")
    target=network()
    target.load_state_dict(initial)
    opt=torch.optim.Adam(net.parameters(),lr=.0003)
    memory=deque(maxlen=5000)
    curve=[]
    best=-np.inf
    updates=0
    decisions=0
    start=time.monotonic()
    selected_at=0
    checkpoint_records=[]
    for ep in range(1,episodes+1):
        if time.monotonic()-start>wall_s:
            break
        env=RMSEpisode(model,innovation(seed,ep))
        obs=env.observation()
        losses=[]
        for slot in range(4):
            epsilon=max(.1,1-.9*decisions/300)
            a=int(rng.integers(13)) if rng.random()<epsilon else greedy(net)(obs,slot)
            nxt,reward,done=env.step(a)
            memory.append((obs,a,reward,nxt,done))
            obs=nxt
            decisions+=1
            if len(memory)>=64:
                batch=[memory[i] for i in rng.choice(len(memory),32,replace=False)]
                states=torch.tensor(np.stack([b[0] for b in batch]))
                acts=torch.tensor([b[1] for b in batch])
                rewards=torch.tensor([b[2] for b in batch],dtype=torch.float32)
                nexts=torch.tensor(np.stack([b[3] for b in batch]))
                terminal=torch.tensor([b[4] for b in batch])
                with torch.no_grad():
                    choice=net(nexts).argmax(1)
                    expected=rewards+(~terminal).float()*target(nexts).gather(1,choice[:,None]).squeeze(1)
                predicted=net(states).gather(1,acts[:,None]).squeeze(1)
                loss=torch.nn.functional.smooth_l1_loss(predicted,expected)
                if not torch.isfinite(loss):
                    raise ValueError("DQN loss nonfinite")
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),10)
                opt.step()
                updates+=1
                losses.append(float(loss.item()))
                if updates%100==0:
                    target.load_state_dict(net.state_dict())
        report=env.report()
        curve.append(dict(episode=ep,decisions=decisions,updates=updates,G=report["G"],
                          rms_N=report["rms_N"],mean_N=report["mean_N"],actions=report["actions"],
                          loss=float(np.mean(losses)) if losses else None,epsilon=epsilon))
        if ep in (50,100):
            score=evaluate(model,greedy(net))
            checkpoint_records.append(dict(episode=ep,G=score["G"]))
            if score["G"]>best:
                best=score["G"]
                selected_at=ep
                torch.save(net.state_dict(),out/"policy.pt")
                write_json(out/"selection.json",dict(episode=ep,**score))
            print("RL",seed,ep,"selection G",score["G"],flush=True)
    if not curve:
        raise RuntimeError("No completed RL episodes")
    if not selected_at:
        score=evaluate(model,greedy(net))
        selected_at=len(curve)
        torch.save(net.state_dict(),out/"policy.pt")
        write_json(out/"selection.json",dict(episode=selected_at,**score))
    net.load_state_dict(torch.load(out/"policy.pt",map_location="cpu",weights_only=True))
    changed=max(float(abs(initial[k]-v).max()) for k,v in net.state_dict().items())
    if not changed>0 or updates==0:
        raise ValueError("Requested training did not update weights")
    result=dict(seed=seed,episodes=len(curve),decisions=decisions,gradient_updates=updates,
                selected_episode=selected_at,checkpoint_sha256=sha256(out/"policy.pt"),
                initial_sha256=sha256(out/"initial.pt"),max_weight_change=changed,
                elapsed_s=time.monotonic()-start,checkpoints=checkpoint_records,
                stop_reason="episode_cap" if len(curve)==episodes else "wall_cap",
                parameters=sum(p.numel() for p in net.parameters()))
    write_json(out/"training_curve.json",curve)
    write_json(out/"result.json",result)
    return net,result


def random_search(model,seed,count,out,wall_s=120):
    rng=np.random.default_rng(np.random.SeedSequence([seed,911]))
    start=time.monotonic()
    curve=[]
    best=-np.inf
    best_seq=None
    candidates={}
    for ep in range(1,count+1):
        if time.monotonic()-start>wall_s:
            break
        seq=rng.integers(0,13,4).tolist()
        env=run_policy(model,lambda obs,slot:int(seq[slot]),innovation(seed,ep))
        report=env.report()
        if report["G"]>best:
            best=report["G"]
            best_seq=list(seq)
        curve.append(dict(episode=ep,**report))
        if ep in (50,100) or ep==count:
            score=evaluate(model,lambda obs,slot:int(best_seq[slot]))
            candidates[ep]=dict(actions=list(best_seq),G=score["G"])
    if len(curve)!=count:
        raise TimeoutError("Random search failed to match RL completed interaction budget")
    winner=max(candidates.values(),key=lambda row:row["G"])
    write_json(out/"random_curve.json",curve)
    write_json(out/"random_selection.json",dict(**winner,episodes=len(curve),decisions=4*len(curve),
                                                elapsed_s=time.monotonic()-start))
    return winner["actions"]


def numerical_enum_audit(model,seq,metrics,out):
    rng=np.random.default_rng(2525)
    best=int(np.argmin(metrics[:,1]))
    known=sequence_id([6,6,2,2])
    ids=sorted(set([0,best,known,*rng.integers(0,len(seq),size=24).tolist()]))
    errors=[]
    for row in ids:
        point=model.point(seq[row])+model.reference
        m,r=force_metrics(point)
        dm,dr=abs(float(m)-metrics[row,0]),abs(float(r)-metrics[row,1])
        if max(dm,dr)>NUMERICAL_TOL_N:
            raise ValueError(f"GPU enumeration metric mismatch: row={row}, mean={dm}, RMS={dr}")
        errors.append(dict(sequence_id=row,mean_error_N=dm,rms_error_N=dr))
    write_json(out/"enumeration_audit.json",dict(status="PASSED",tolerance_N=NUMERICAL_TOL_N,
                                                records=errors))


def distribution(reports,off_rms):
    rms=np.array([r["rms_N"] for r in reports])
    means=np.array([r["mean_N"] for r in reports])
    gain=(off_rms-rms)/off_rms
    rng=np.random.default_rng(20261125)
    bootstrap=rng.choice(gain,(5000,len(gain)),replace=True).mean(1)
    return dict(rms_N=float(rms.mean()),rms_std_N=float(rms.std(ddof=1)),
                rms_p025_N=float(np.quantile(rms,.025)),rms_p975_N=float(np.quantile(rms,.975)),
                G=float(gain.mean()),G_percent=float(100*gain.mean()),
                mean_gain_mc95_percent=(100*np.quantile(bootstrap,[.025,.975])).tolist(),
                improvement_fraction=float(np.mean(gain>0)),mean_force_N=float(means.mean()),
                command_mass_kg=float(np.mean([r["command_mass_kg"] for r in reports])),
                episodes=len(reports),uncertainty="Monte Carlo conditional on this fitted proxy and one fixed physical snapshot")


def diagnose(model,policies,fixed,out):
    # This lock precedes every read of final diagnostic innovations.
    write_json(out/"candidate_lock.json",dict(
        policy_checkpoints={str(seed):sha256(out/f"seed_{seed}/policy.pt") for seed in policies},
        fixed=fixed,diagnostic_innovations=list(DIAGNOSTIC),selection_innovations=list(SELECTION),
        frozen_before_diagnostic=True,rl_ready=False,cfd_replacement_accepted=False))
    reports={}
    for label,sequence in fixed.items():
        reports[label]=[run_policy(model,lambda obs,slot,seq=sequence:int(seq[slot]),seed).report()
                        for seed in DIAGNOSTIC]
        print("Diagnostic fixed",label,flush=True)
    feedback={}
    for seed,net in policies.items():
        policy=greedy(net)
        label=f"RL_seed{seed}"
        nominal=run_policy(model,policy)
        reports[label]=[]
        ablated=[]
        for index,noise in enumerate(DIAGNOSTIC):
            env=run_policy(model,policy,noise)
            reports[label].append(env.report())
            if index<8:
                np.savez_compressed(out/f"seed_{seed}"/f"diagnostic_{noise}.npz",
                    physical_time=.6+DT*np.arange(1,5001),forces=env.forces,
                    commands=command_path(env.selected),actions=env.selected,noise_seed=noise)
            ablated.append(run_policy(model,policy,noise,"clock_only").report())
        fixed_label=f"RL_seed{seed}_nominal_open_loop"
        reports[fixed_label]=[run_policy(model,lambda obs,slot,seq=nominal.selected:int(seq[slot]),noise).report()
                              for noise in DIAGNOSTIC]
        reports[f"RL_seed{seed}_force_history_ablated"]=ablated
        sequences=[tuple(r["actions"]) for r in reports[label]]
        feedback[str(seed)]=dict(
            nominal_actions=nominal.selected,deterministic_nominal=nominal.report(),
            distinct_sequences=len(set(sequences)),
            fraction_same_as_nominal=float(np.mean([list(s)==nominal.selected for s in sequences])),
            ablated_distinct_sequences=len({tuple(r["actions"]) for r in ablated}),
            ablated_mean_G=float(np.mean([r["G"] for r in ablated])),
            matched_action_fraction_with_ablation=float(np.mean(
                [r["actions"]==a["actions"] for r,a in zip(reports[label],ablated)])),
            ablation_scope="force bins and validity mask zeroed; previous action, clock and mass retained; distribution-shift diagnostic")
        np.savez_compressed(out/f"seed_{seed}"/"nominal.npz",physical_time=.6+DT*np.arange(1,5001),
                            forces=nominal.forces,commands=command_path(nominal.selected),actions=nominal.selected)
        print("Diagnostic policy",seed,feedback[str(seed)]["distinct_sequences"],flush=True)
    write_json(out/"diagnostic_rollouts.json",reports)
    write_json(out/"feedback_audit.json",feedback)
    summary={label:distribution(episodes,model.off_rms) for label,episodes in reports.items()}
    write_json(out/"diagnostic_summary.json",summary)
    return summary,feedback

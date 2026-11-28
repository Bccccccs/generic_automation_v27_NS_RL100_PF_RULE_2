"""Masked Double DQN, matched random search and stratified beam controls."""
from collections import deque
import json
import time
import numpy as np
import torch

from flow_control.cli import taskb_ssnn as cli,taskb_v3 as v3
from flow_control.rom import taskb_v3_residual as residual
from .rl_trial import write_json,sha256
from .v3_rms import command_path,force_metrics,network as legacy_network
from .v3_rms_trial import distribution
from .v3_combinations import (ComboEpisode,run_combo,combo_network,masked_greedy,SOFTWARE_TOL_N)

SEEDS=(17,29,43)
SELECTION=tuple(range(82000,82016))
DIAGNOSTIC=tuple(range(83000,83064))


def innovation(seed,episode):
    return int(np.random.SeedSequence([seed,episode,20261125,42]).generate_state(1)[0])


def fixed_policy(sequence):
    return lambda obs,slot,mask:int(sequence[slot])


def configure_noise_banks(offset):
    global SELECTION,DIAGNOSTIC
    SELECTION=tuple(range(82000+offset,82016+offset))
    DIAGNOSTIC=tuple(range(83000+offset,83064+offset))


def sample_action(model,mask,rng,exploration):
    legal=np.flatnonzero(mask)
    if exploration=="uniform":
        return int(rng.choice(legal))
    groups={}
    for action in legal:
        kind=model.spec["records"][action]["kind"]
        groups.setdefault(kind,[]).append(int(action))
    group=list(groups)[int(rng.integers(len(groups)))]
    return int(rng.choice(groups[group]))


def evaluate(model,policy,seeds=None):
    seeds=SELECTION if seeds is None else seeds
    episodes=[run_combo(model,policy,noise).report() for noise in seeds]
    return dict(G=float(np.mean([e["G"] for e in episodes])),episodes=episodes)


def preflight(model,out):
    begin=time.monotonic()
    singles=[i for i,row in enumerate(model.spec["records"]) if row["kind"]=="single"]
    pairs=[i for i,row in enumerate(model.spec["records"]) if row["kind"]=="same_sign_pair"]
    mixed=[i for i,row in enumerate(model.spec["records"]) if row["kind"]=="mixed_pair"]
    sequences=[[0,0,0,0],[6,6,2,2],[12,2,7,2],[8,9,7,2]]
    sequences += [[i,0,0,0] for i in singles]
    sequences += [[i,0,i,0] for i in [*pairs[::max(1,len(pairs)//5)],*mixed[::max(1,len(mixed)//5)]]]
    rng=np.random.default_rng(261125)
    for _ in range(8):
        remaining=8;seq=[]
        for slot in range(4):
            legal=np.flatnonzero(model.cost_units<=remaining)
            chosen=int(rng.choice(legal))
            seq.append(chosen);remaining-=model.cost_units[chosen]
        sequences.append(seq)
    records=[]
    for number,seq in enumerate(sequences):
        if model.cost_units[seq].sum()>8:
            continue
        commands=command_path(seq,model.actions)
        expected=cli.predict("ssnn",model.base,model.mapping,commands)
        actual=model.point(seq)
        point_error=float(abs(actual-expected).max())
        row=dict(actions=[int(a) for a in seq],point_max_error_N=point_error)
        if point_error>SOFTWARE_TOL_N:
            write_json(out/"preflight_failure.json",row)
            raise ValueError(f"Expanded point mismatch {point_error}")
        if number<4 or number==len(sequences)-1:
            x,gate=v3.command_inputs(commands,model.mapping)
            draw=residual.draw(model.head,None,x,gate,seed=621125,particles=1)[0]
            full=model.reference+draw*np.asarray(model.frozen["output_scale_n"],np.float32)+expected.astype(np.float32)
            episode=run_combo(model,fixed_policy(seq),621125)
            error=float(abs(episode.forces-full).max())
            row["native_particle_max_error_N"]=error
            row["reward_identity_error"]=abs(episode.report()["G"]-episode.return_sum)
            if error>SOFTWARE_TOL_N or row["reward_identity_error"]>1e-12:
                write_json(out/"preflight_failure.json",row)
                raise ValueError(f"Expanded residual/reward mismatch {error}")
            for n in (500,1000,1500):
                e=float(abs(model.trajectory(seq,621125,n)-full[:n]).max())
                row[f"prefix_{n}_max_error_N"]=e
                if e>SOFTWARE_TOL_N:
                    raise ValueError("Prefix mismatch")
            if number==0 and np.count_nonzero(episode.forces-model.reference):
                raise ValueError("All-off residual invariant failed")
            np.savez_compressed(out/f"preflight_{number}.npz",commands=commands,forces=episode.forces,canonical=full)
        records.append(row)
    gpu_sequences=np.array([row["actions"] for row in records[::max(1,len(records)//12)]],np.int64)
    gpu=model.score_sequences(gpu_sequences)
    for seq,score in zip(gpu_sequences,gpu):
        mean,rms=force_metrics(model.point(seq)+model.reference)
        error=max(abs(float(mean)-score[0]),abs(float(rms)-score[1]))
        if error>SOFTWARE_TOL_N:
            raise ValueError(f"Expanded GPU metric mismatch {error}")
    write_json(out/"preflight.json",dict(status="PASSED",elapsed_s=time.monotonic()-begin,
        software_tolerance_N=SOFTWARE_TOL_N,records=records,gpu_cases=len(gpu_sequences)))


def beam_search(model,out,width=8):
    begin=time.monotonic()
    beam=[()]
    stages=[]
    for slot in range(4):
        candidates=[]
        for prefix in beam:
            remaining=8-int(model.cost_units[list(prefix)].sum()) if prefix else 8
            for action in np.flatnonzero(model.cost_units<=remaining):
                candidates.append((*prefix,int(action)))
        full=np.array([seq+(0,)*(4-len(seq)) for seq in candidates],np.int64)
        scores=model.score_sequences(full)
        kept=[]
        used=model.cost_units[full].sum(1)
        for units in range(9):
            ids=np.flatnonzero(used==units)
            ranked=ids[np.argsort(scores[ids,1],kind="stable")[:width]]
            kept.extend(ranked.tolist())
        beam=[candidates[i] for i in kept]
        stages.append(dict(slot=slot+1,scored=len(candidates),retained=len(beam),
                           best_rms_N=float(scores[:,1].min()),elapsed_s=time.monotonic()-begin))
        print("Beam",stages[-1],flush=True)
        write_json(out/"beam_state.json",stages)
    ranking=np.argsort(scores[:,1],kind="stable")
    # Freeze candidate construction on deterministic scores before selection-bank reevaluation.
    pool=full[ranking[:16]].tolist()
    write_json(out/"beam_deterministic_pool.json",dict(sequences=pool,
        deterministic_best=pool[0],stages=stages,beam_per_mass_stratum=width,
        scope="heuristic stratified beam; no claim of exhaustive/global optimum"))
    selection=[dict(actions=seq,**evaluate(model,fixed_policy(seq))) for seq in pool]
    selected=max(selection,key=lambda row:row["G"])
    write_json(out/"beam_selection.json",dict(selected=selected,candidates=selection))
    np.savez_compressed(out/"beam_final_scores.npz",sequences=full,mean_N=scores[:,0],rms_N=scores[:,1],
                        mass_units=used)
    return dict(beam_deterministic=pool[0],beam_selected=selected["actions"])


def train_seed(model,seed,out,episodes,seconds,exploration="uniform"):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    net=combo_network(len(model.actions))
    initial={k:v.clone() for k,v in net.state_dict().items()}
    torch.save(initial,out/"initial.pt")
    target=combo_network(len(model.actions));target.load_state_dict(initial)
    optimizer=torch.optim.Adam(net.parameters(),lr=.0003)
    memory=deque(maxlen=10000)
    curve=[];checkpoints=[];updates=0;decisions=0;best=-np.inf
    start=time.monotonic()
    try:
        for ep in range(1,episodes+1):
            if time.monotonic()-start>seconds:
                break
            env=ComboEpisode(model,innovation(seed,ep));obs=env.observation();losses=[]
            for slot in range(4):
                mask=env.legal_mask()
                epsilon=max(.1,1-.9*decisions/600)
                action=sample_action(model,mask,rng,exploration) if rng.random()<epsilon else masked_greedy(net)(obs,slot,mask)
                assert mask[action]
                nxt,reward,done=env.step(action)
                next_mask=env.legal_mask()
                memory.append((obs,action,reward,nxt,done,next_mask.copy()))
                obs=nxt;decisions+=1
                if len(memory)>=64:
                    batch=[memory[i] for i in rng.choice(len(memory),32,replace=False)]
                    states=torch.tensor(np.stack([b[0] for b in batch]))
                    action_ids=torch.tensor([b[1] for b in batch])
                    rewards=torch.tensor([b[2] for b in batch],dtype=torch.float32)
                    nexts=torch.tensor(np.stack([b[3] for b in batch]))
                    terminal=torch.tensor([b[4] for b in batch])
                    masks=torch.tensor(np.stack([b[5] for b in batch]))
                    with torch.no_grad():
                        q=net(nexts).masked_fill(~masks,-torch.inf)
                        chosen=q.argmax(1)
                        if not masks.gather(1,chosen[:,None]).all():
                            raise ValueError("DQN bootstrap selected illegal next action")
                        continuation=target(nexts).gather(1,chosen[:,None]).squeeze(1)
                        expected=rewards+(~terminal).float()*continuation
                    predicted=net(states).gather(1,action_ids[:,None]).squeeze(1)
                    loss=torch.nn.functional.smooth_l1_loss(predicted,expected)
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite expanded DQN loss")
                    optimizer.zero_grad();loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),10)
                    optimizer.step();updates+=1;losses.append(float(loss.item()))
                    if updates%100==0:target.load_state_dict(net.state_dict())
            report=env.report()
            curve.append(dict(episode=ep,decisions=decisions,updates=updates,
                              G=report["G"],actions=report["actions"],command_mass_kg=report["command_mass_kg"],
                              loss=float(np.mean(losses)) if losses else None,epsilon=epsilon))
            if ep%50==0:
                score=evaluate(model,masked_greedy(net))
                checkpoints.append(dict(episode=ep,G=score["G"]))
                if score["G"]>best:
                    best=score["G"];torch.save(net.state_dict(),out/"policy.pt")
                    write_json(out/"selection.json",dict(episode=ep,**score))
                write_json(out/"training_curve.json",curve)
                print("Expanded RL",seed,ep,score["G"],flush=True)
        if not curve:raise RuntimeError("No complete expanded RL episode")
        if not (out/"policy.pt").exists():
            score=evaluate(model,masked_greedy(net))
            torch.save(net.state_dict(),out/"policy.pt")
            write_json(out/"selection.json",dict(episode=len(curve),**score))
        net.load_state_dict(torch.load(out/"policy.pt",map_location="cpu",weights_only=True))
        change=max(float(abs(initial[k]-v).max()) for k,v in net.state_dict().items())
        if not change>0 or updates==0:raise ValueError("Expanded trial did not learn")
        result=dict(seed=seed,episodes=len(curve),decisions=decisions,gradient_updates=updates,
            selected_episode=json.loads((out/"selection.json").read_text())["episode"],
            weight_change_max=change,weight_sha256=sha256(out/"policy.pt"),
            initial_sha256=sha256(out/"initial.pt"),elapsed_s=time.monotonic()-start,
            checkpoints=checkpoints,parameters=sum(p.numel() for p in net.parameters()),
            stop_reason="episode_cap" if len(curve)==episodes else "wall_cap",
            mask_selection_and_bootstrap_verified=True,exploration=exploration)
        write_json(out/"training_curve.json",curve);write_json(out/"result.json",result)
        return net,result
    except KeyboardInterrupt:
        torch.save(dict(network=net.state_dict(),target=target.state_dict(),optimizer=optimizer.state_dict(),
            memory=list(memory),torch_rng=torch.get_rng_state(),numpy_rng=rng.bit_generator.state,
            decisions=decisions,updates=updates),out/"interrupted.pt")
        write_json(out/"training_curve.json",curve)
        raise


def random_search(model,seed,count,out,seconds,exploration="uniform"):
    rng=np.random.default_rng(np.random.SeedSequence([seed,4242]));start=time.monotonic()
    curve=[];best=-np.inf;best_seq=None;candidates=[]
    for ep in range(1,count+1):
        if time.monotonic()-start>seconds:
            raise TimeoutError("Random baseline cannot match completed RL interactions within its budget")
        env=ComboEpisode(model,innovation(seed,ep))
        for slot in range(4):
            env.step(sample_action(model,env.legal_mask(),rng,exploration))
        report=env.report();curve.append(dict(episode=ep,**report))
        if report["G"]>best:best=report["G"];best_seq=list(env.selected)
        if ep%50==0 or ep==count:
            candidates.append(dict(actions=best_seq,episode=ep,**evaluate(model,fixed_policy(best_seq))))
    winner=max(candidates,key=lambda row:row["G"])
    write_json(out/"random_curve.json",curve)
    write_json(out/"random_selection.json",dict(**winner,completed_episodes=count,completed_decisions=4*count,
                                              elapsed_s=time.monotonic()-start))
    return winner["actions"]


def diagnose(model,policies,fixed,legacy_path,out):
    from .v3_combinations import masked_greedy
    old=legacy_network()
    old.load_state_dict(torch.load(legacy_path,map_location="cpu",weights_only=True))
    def legacy(obs,slot,mask):
        with torch.inference_mode():
            q=old(torch.from_numpy(obs)).masked_fill(~torch.from_numpy(mask[:13]),-torch.inf)
            return int(q.argmax().item())
    # Freeze all participants, including the existing policy, before final innovations are used.
    write_json(out/"candidate_lock.json",dict(
        policy_weights={str(s):sha256(out/f"seed_{s}/policy.pt") for s in policies},
        old_RL43_sha256=sha256(legacy_path),fixed=fixed,selection_noise=list(SELECTION),
        final_noise=list(DIAGNOSTIC),frozen_before_final=True))
    reports={};feedback={}
    for label,seq in fixed.items():
        reports[label]=[run_combo(model,fixed_policy(seq),noise).report() for noise in DIAGNOSTIC]
        print("Expanded diagnostic fixed",label,flush=True)
    reports["old_RL43_feedback"]=[run_combo(model,legacy,noise).report() for noise in DIAGNOSTIC]
    for seed,net in policies.items():
        policy=masked_greedy(net)
        nominal=run_combo(model,policy)
        group=[];ablated=[]
        for index,noise in enumerate(DIAGNOSTIC):
            env=run_combo(model,policy,noise);group.append(env.report())
            if index<8:
                np.savez_compressed(out/f"seed_{seed}"/f"diagnostic_{noise}.npz",forces=env.forces,
                    commands=command_path(env.selected,model.actions),actions=env.selected,noise_seed=noise)
            ablated.append(run_combo(model,policy,noise,True).report())
        label=f"RL_seed{seed}"
        reports[label]=group
        reports[label+"_nominal_open_loop"]=[run_combo(model,fixed_policy(nominal.selected),noise).report()
                                               for noise in DIAGNOSTIC]
        reports[label+"_history_ablated"]=ablated
        feedback[str(seed)]=dict(nominal_actions=nominal.selected,nominal_report=nominal.report(),
            distinct_sequences=len({tuple(r["actions"]) for r in group}),
            fraction_nominal=float(np.mean([r["actions"]==nominal.selected for r in group])),
            fraction_ablation_same=float(np.mean([r["actions"]==a["actions"] for r,a in zip(group,ablated)])),
            ablation_scope="history and validity zeroed; distribution-shift diagnostic",
            action_counts={str(action):sum(r["actions"].count(action) for r in group)
                           for action in sorted({a for r in group for a in r["actions"]})})
        np.savez_compressed(out/f"seed_{seed}"/"nominal.npz",forces=nominal.forces,
            commands=command_path(nominal.selected,model.actions),actions=nominal.selected)
        print("Expanded diagnostic policy",seed,feedback[str(seed)]["distinct_sequences"],flush=True)
    summary={name:distribution(group,model.off_rms) for name,group in reports.items()}
    write_json(out/"diagnostic_rollouts.json",reports)
    write_json(out/"diagnostic_summary.json",summary)
    write_json(out/"feedback_audit.json",feedback)
    return summary,feedback

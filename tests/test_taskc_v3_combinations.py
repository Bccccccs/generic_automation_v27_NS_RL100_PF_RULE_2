"""Expanded signed-action budgets and masked exploration/Double-DQN regression."""
from pathlib import Path
from types import SimpleNamespace
import hashlib,json

import numpy as np
import pytest
torch=pytest.importorskip("torch")

from flow_control.taskc.v3_combinations import ComboEpisode,masked_greedy,build_catalog
from flow_control.taskc.v3_rms import force_metrics,catalog
from flow_control.taskc import v3_combo_trial as trial


@pytest.fixture
def model():
    actions=np.zeros((4,6))
    actions[1,0]=.715
    actions[2,0]=1.43
    actions[3,[0,2]]=1.43
    t=np.arange(5000)*.0001
    reference=np.tile((100+10*np.sin(30*t))[:,None],(1,6))
    def trajectory(seq,seed=None,n=5000):
        result=reference[:n].copy()
        for slot,action in enumerate(seq):
            lo,hi=500*slot,min(n,500*(slot+1))
            if hi>lo:result[lo:hi]+=actions[action]*np.sin(30*t[lo:hi,None])
        return result
    mean,rms=force_metrics(reference)
    return SimpleNamespace(actions=actions,cost_units=np.array([0,1,2,4]),reference=reference,
        off_mean=mean,off_rms=rms,force_mean=np.zeros(6),force_scale=np.ones(6),trajectory=trajectory)


def test_budget_mask_downgrades_and_forces_off(model):
    env=ComboEpisode(model)
    assert env.legal_mask().all()
    env.step(3);env.step(3)
    np.testing.assert_array_equal(env.legal_mask(),[True,False,False,False])
    with pytest.raises(ValueError,match="remaining mass"):
        env.step(1)
    env.step(0);env.step(0)
    assert env.report()["command_mass_kg"]==pytest.approx(.286)
    assert len(env.forces)==5000
    env=ComboEpisode(model)
    env.step(3);env.step(2);env.step(1)
    np.testing.assert_array_equal(env.legal_mask(),[True,True,False,False])
    env.step(1)
    assert env.used_units==8


def test_greedy_respects_mask_even_when_illegal_value_is_largest():
    class Fixed(torch.nn.Module):
        def forward(self,obs):
            return torch.tensor([0.,1.,50.,100.])
    policy=masked_greedy(Fixed())
    assert policy(np.zeros(1058,np.float32),0,np.array([True,True,False,False]))==1


def test_grouped_exploration_gives_waiting_a_category_and_obeys_mask():
    spec={"records":[{"kind":"off"}]+[{"kind":"single"}]*20+[{"kind":"mixed_pair"}]*2}
    model=SimpleNamespace(spec=spec)
    rng=np.random.default_rng(17)
    samples=[trial.sample_action(model,np.ones(23,bool),rng,"grouped") for _ in range(3000)]
    fraction=np.mean(np.array(samples)==0)
    assert .29<fraction<.38
    mask=np.zeros(23,bool)
    mask[0]=True
    assert all(trial.sample_action(model,mask,rng,"grouped")==0 for _ in range(10))


def test_bootstrap_mask_and_random_receipt_regression(model,tmp_path,monkeypatch):
    torch.set_num_threads(1)
    def controlled(count):
        net=torch.nn.Linear(1058,count)
        with torch.no_grad():
            net.weight.zero_()
            net.bias.copy_(torch.tensor([0.,1.,5.,100.]))
        return net
    monkeypatch.setattr(trial,"combo_network",controlled)
    monkeypatch.setattr(trial,"SELECTION",(1,2))
    # The trainer's live assertion must reject any bootstrap argmax outside next_mask.
    network,result=trial.train_seed(model,17,tmp_path,episodes=20,seconds=10)
    assert result["gradient_updates"]==17
    assert result["mask_selection_and_bootstrap_verified"]
    chosen=trial.random_search(model,17,20,tmp_path,seconds=10)
    saved=json.loads((tmp_path/"random_selection.json").read_text())
    assert saved["completed_episodes"]==20
    assert saved["completed_decisions"]==80
    assert len(saved["episodes"])>=1
    assert model.cost_units[chosen].sum()<=8


def test_catalog_observed_joint_vectors_and_marginal_extrapolation(tmp_path):
    source=tmp_path/"data";train=source/"train";train.mkdir(parents=True)
    mono=train/"mono.npz";pair=train/"pair.npz"
    np.savez(mono,u_cmd_kg_s=catalog()[0])
    vector=np.zeros((2,6));vector[1,[0,1]]=1.43
    np.savez(pair,u_cmd_kg_s=vector)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    (source/"dataset_manifest.csv").write_text(
        "case_id,split,npz_native\nmono,train,train/mono.npz\npair,train,train/pair.npz\nsealed,sealed,sealed/closed.npz\n")
    freeze=dict(dataset=dict(dataset_manifest=dict(path=str(source/"dataset_manifest.csv")),
        participation=dict(fit=[dict(case_id="mono"),dict(case_id="pair")]),
        inputs={str(mono):sha(mono),str(pair):sha(pair)}))
    bundle=tmp_path/"bundle";bundle.mkdir()
    (bundle/"freeze_manifest.json").write_text(json.dumps(freeze))
    spec=build_catalog(bundle)
    records=spec["records"]
    assert all(np.count_nonzero(r["units"])<=2 and sum(abs(q) for q in r["units"])<=4 for r in records)
    mixed=[r for r in records if r["kind"]=="mixed_pair"]
    assert mixed and all(not r["exact_training_vector"] for r in mixed)
    assert all(max(abs(q) for q in r["units"])<=2 for r in mixed)
    joint=next(r for r in records if r["units"]==[2,2,0,0,0,0])
    assert joint["exact_training_vector"] and joint["training_cases"]==["pair"]
    marginal=next(r for r in records if r["units"]==[0,2,0,0,0,0])
    assert not marginal["exact_training_vector"]

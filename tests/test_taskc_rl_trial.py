from types import SimpleNamespace
import numpy as np
import pytest
from flow_control.taskc.environment import LinearROM, objective_cost, validate_config
from flow_control.taskc.rl_trial import PulseEpisode, action_catalog, make_network
from test_taskc_rewards import config


def fake_data(slots=2):
    n=slots*400
    data=SimpleNamespace(model=LinearROM([np.zeros((6,6))],[np.eye(6)],np.zeros(6),.001),
        reference=np.zeros((n+20,6)),y=np.zeros((n+20,6)),u=np.zeros((n+20,6)),na=1,nb=1,
        steps=n,config=dict(episode_slots=slots,gas_weight_per_kg=.05,switch_weight_per_component=.001),
        obs_mean=np.zeros(18),obs_scale=np.ones(18),times=np.arange(n+20)*.001,
        reward_config=dict(mean_mode='minimize_upward_mean',upward_sign=1,mean_reference_N=0.,
            mean_scale_N=10.,rms_scale_N=10.,mean_weight=1.,rms_weight=1.))
    return data


def test_signed_mean_objective_does_not_drive_negative_force_to_zero():
    c=fake_data().reward_config
    assert objective_cost(-20.,5.,c)<objective_cost(-10.,5.,c)<objective_cost(0.,5.,c)
    assert objective_cost(-20.,2.,c)<objective_cost(-20.,5.,c)
    assert validate_config(config(**c))['mean_mode']=='minimize_upward_mean'
    with pytest.raises(ValueError): validate_config(config(**{**c,'upward_sign':0}))


def test_pulses_recovery_budget_and_exact_terminal_objective():
    d=fake_data();e=PulseEpisode(d,2);total=0.
    for action in (2,3):
        obs,r,done=e.step(action);total+=r
    assert done and np.isfinite(obs).all()
    actual=np.array([r['actual'] for r in e.env.logs])
    assert np.all((actual>0).sum(1)<=1)
    np.testing.assert_allclose(actual[:100,0],2.86)
    np.testing.assert_allclose(actual[100:400],0)
    np.testing.assert_allclose(actual[400:500,1],1.43)
    np.testing.assert_allclose(actual[500:800],0)
    rep=e.report()
    assert rep['gas_kg']==pytest.approx(.429)
    assert rep['switches']==4
    expected=-objective_cost(rep['mean_N'],rep['rms_N'],d.reward_config)-.05*.429-.001*4
    assert total==pytest.approx(expected)
    with pytest.raises(RuntimeError):e.step(0)


def test_policy_cannot_read_future_reference_or_truth():
    a=fake_data();b=fake_data()
    b.reference[403:]=99999
    b.y[3:]=99999  # after initialization true delta must never be read
    ea,eb=PulseEpisode(a,2),PulseEpisode(b,2)
    np.testing.assert_array_equal(ea.observation(),eb.observation())
    oa,ra,_=ea.step(1);ob,rb,_=eb.step(1)
    np.testing.assert_array_equal(oa,ob);assert ra==rb


def test_catalog_and_network_shape():
    torch=pytest.importorskip('torch')
    actions,labels=action_catalog()
    assert actions.shape==(13,6) and len(labels)==13
    assert np.all((actions>0).sum(1)<=1)
    net=make_network(1269,13)
    assert net(torch.zeros((4,1269))).shape==(4,13)

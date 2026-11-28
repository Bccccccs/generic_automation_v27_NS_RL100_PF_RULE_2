"""RMS-only causal histories, complete-window reward, signed action constraints."""
from types import SimpleNamespace
import numpy as np
import pytest

torch=pytest.importorskip("torch")
from flow_control.taskc.v3_rms import RMSEpisode,catalog,command_path,force_metrics,sequence_id


@pytest.fixture
def model():
    t=np.arange(1,5001)*.0001
    reference=np.repeat((100+20*np.sin(34*t))[:,None],6,axis=1)
    actions,labels=catalog()
    def trajectory(sequence,seed=None,n=5000):
        command=command_path(sequence,n=n)
        active=np.maximum.accumulate(np.any(command!=0,axis=1))
        result=reference[:n].copy()
        result[active]=.8*result[active]+1000
        return result
    mean,rms=force_metrics(reference)
    return SimpleNamespace(reference=reference,actions=actions,labels=labels,force_mean=np.zeros(6),
                           force_scale=np.ones(6),off_mean=mean,off_rms=rms,trajectory=trajectory)


def test_signed_catalog_and_known_control():
    actions,_=catalog()
    assert actions.shape==(13,6)
    assert np.all(np.count_nonzero(actions,axis=1)<=1)
    assert actions[2,0]==actions[6,2]==1.43
    path=command_path([6,6,2,2])
    assert np.array_equal(path[:1000],np.tile(actions[6],(1000,1)))
    assert np.array_equal(path[1000:2000],np.tile(actions[2],(1000,1)))
    assert np.count_nonzero(path[2000:])==0
    assert np.sum(abs(path))*.0001==pytest.approx(.286)
    assert sequence_id([12,12,12,12])==28560


def test_force_history_preserves_order_and_marks_initial_missing(model):
    episode=RMSEpisode(model)
    obs=episode.observation()
    assert obs.shape==(1058,)
    assert np.count_nonzero(obs[:1050])==0
    episode.step(0)
    obs=episode.observation()
    bins=obs[:900].reshape(150,6)
    np.testing.assert_allclose(bins[-50:],model.reference[:500].reshape(50,10,6).mean(1),rtol=1e-6)
    assert obs[900:1050].sum()==50
    assert np.count_nonzero(bins[:100])==0
    assert bins[-1,0]!=bins[-50,0]


def test_mean_increase_and_gas_do_not_enter_rms_reward(model):
    episode=RMSEpisode(model)
    rewards=[episode.step(2)[1] for _ in range(4)]
    report=episode.report()
    assert report["mean_N"]>model.off_mean
    assert report["G"]>0
    assert sum(rewards)==pytest.approx(report["G"],abs=1e-12)
    assert report["rms_N"]==pytest.approx(.8*model.off_rms)
    assert report["command_mass_kg"]==pytest.approx(.286)
    assert len(episode.forces)==5000
    with pytest.raises(ValueError):
        episode.step(0)


def test_zero_control_has_zero_gain_and_rms_sums_regions_first(model):
    episode=RMSEpisode(model)
    for _ in range(4):
        _,reward,_=episode.step(0)
        assert reward==0.
    assert episode.report()["command_mass_kg"]==0.
    t=np.arange(50)
    force=np.zeros((50,6))
    force[:,0]=t
    force[:,1]=-t
    assert force[:,0].std()>0
    assert force_metrics(force)==(0.,0.)

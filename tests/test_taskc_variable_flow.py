import numpy as np
import pytest

pytest.importorskip("torch")
from flow_control.taskc import variable_flow_bank as bank, variable_flow_rl as rl


def catalogue():
    pair = np.zeros(24)
    pair[:2] = [.715,-.715]
    same = abs(pair)
    return bank.catalogue(dict(commands=[np.zeros(24),pair,same],
                               labels=["off","fixed mixed","fixed same"], groups=["off","mixed","same"]))


def test_continuous_policy_outputs_float_and_can_hold_at_either_endpoint():
    chart = catalogue()
    commands, groups = np.asarray(chart["commands"]), chart["groups"]
    weights = rl._initial(17,groups,np.zeros(6),np.ones(6),"continuous")
    weights["route_bias"][1] = 12.
    weights["gate_bias"][4] = 12.
    history = np.zeros((100,6),dtype=np.float32)

    for raw,expected in ((.32,.32*1.43),(2.,1.43),(-2.,-1.43)):
        weights["mean_bias"][0] = raw
        route = flow = 0
        actions = []
        for step in range(100):
            route,flow = rl.decision(weights,history,route,flow,step)
            actions.append(rl.command(commands,route,flow))
        np.testing.assert_allclose(np.asarray(actions)[:,0],expected,atol=5e-8)
        np.testing.assert_array_equal(np.asarray(actions)[:,1:],0.)
        if abs(raw)>1:
            assert abs(np.asarray(actions)).sum()*.1 == pytest.approx(14.3)

    weights["gate_bias"][1] = 20.
    route,flow = rl.decision(weights,history,0,0.,0)
    assert (route,flow) == (1,-.715)
    weights["route_bias"][25] = 30.
    route,flow = rl.decision(weights,history,0,0.,0)
    assert (route,flow) == (25,0.)
    np.testing.assert_array_equal(rl.command(commands,route,flow),commands[25])


def test_response_keeps_same_port_and_interpolates_floating_flow():
    chart = catalogue()
    commands = np.asarray(chart["commands"])
    primitive, ids = bank.profiles(commands)
    on = np.zeros((len(primitive),bank.HOLD+1,bank.TICKS,6),np.float32)
    release = np.zeros((len(primitive),bank.HOLD,bank.TAIL,bank.TICKS,6),np.float32)
    for i, q in enumerate(primitive):
        on[i] = np.arange(bank.HOLD+1)[:,None,None]*q.sum()
    attenuation = np.ones((bank.TAIL,bank.TICKS,6),np.float32)
    response = bank.Response(np,commands,on,release,ids,attenuation)
    response.reset(1)
    for s in range(100):
        wave = response.step(np.array([1]),np.array([.242],np.float32),s)
        np.testing.assert_allclose(wave, min(s,bank.HOLD)*.242*1.43,atol=2e-6)
    response.reset(1)
    for s in range(5):
        response.step(np.array([25]),np.array([0.],np.float32),s)
    wave = response.step(np.array([1]),np.array([.5],np.float32),5)
    np.testing.assert_allclose(wave,5*.715,atol=2e-6)
    assert response.age[0,0] == 6


@pytest.mark.parametrize("legacy", [False, True])
def test_variable_flow_training_uses_registered_model_and_selection(tmp_path, monkeypatch, legacy):
    from flow_control.cli import taskc_variable_flow_train as cli

    experiment = {"trained_model": "attention64"} if legacy else {
        "trained_model": cli.prior.TRAIN_MODEL, "selection_model": cli.prior.TRAIN_MODEL}
    cli.save(tmp_path / "experiment.json", experiment)
    chart = catalogue()
    cli.save(tmp_path / "catalogue.json", chart)
    for split in ("train", "selection"):
        np.save(tmp_path / f"background_{split}.npy", np.zeros((1, 1, 6)))
    profiles = {"attention64": (1.0,), "local": (3.0,)}
    monkeypatch.setattr(cli, "load_parameters", lambda path: profiles)
    monkeypatch.setattr(cli, "audit_rollout", lambda *args: {})
    monkeypatch.setattr(cli.prior, "SEEDS", (17,))

    def fit(seed, mode, background, commands, groups, profile, *args, **kwargs):
        assert profile == profiles["attention64" if legacy else "local"]
        return {"weight": np.zeros(1)}, [dict(decisions=cli.prior.UPDATES * cli.prior.BATCH * cli.prior.SLOTS)]

    def rollout(weights, background, commands, profile, device):
        return {"gain_N": np.asarray(profile)}

    monkeypatch.setattr(cli.rl, "fit", fit)
    monkeypatch.setattr(cli.rl, "rollout", rollout)
    entries, _ = cli.train_mode(tmp_path, tmp_path, "continuous", 0, None, None)
    assert entries[0]["selection_N"] == (1.0 if legacy else 3.0)

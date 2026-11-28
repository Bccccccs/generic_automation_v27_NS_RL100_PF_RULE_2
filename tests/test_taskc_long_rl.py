import numpy as np
import pytest

pytest.importorskip("torch")
from flow_control.taskc import long_rl as rl


def setup_case(slots=12):
    actions = np.zeros((5,24))
    actions[1,0] = 1.43
    actions[2,1:3] = (.715,.715)
    actions[3,1:3] = (.715,-.715)
    actions[4,3] = -.715
    groups = ["off","single","same","mixed","single"]
    rng = np.random.default_rng(117)
    bg = rng.normal(5,2,(8,(slots+4)*100,6)).astype(np.float32)
    kernels = rng.normal(.1,.6,(5,5,4,100,6)).astype(np.float32)
    kernels[0,0] = 0
    initial = rng.normal(.2,.3,(5,4,100,6)).astype(np.float32)
    initial[0] = 0
    return bg,kernels,initial,actions,groups


def test_timing_masks_and_mass():
    _,_,_,a,g = setup_case(12)
    assert rl.budget_units(100) == 80
    # a[2] and a[3] both blow at port 2. Refuse a third identical level across catalogue choices.
    const = rl._constants(np,a,rl.group_prior(g))
    valid,p = rl._allowed(const,np.array([2,1]),np.array([3,0]),np.array([9,0]))
    assert not valid[0,2] and not valid[0,3] and valid[0,1]
    assert valid[1].tolist()==[True,False,False,False,False]
    np.testing.assert_allclose(p.sum(1),1.)
    for u in [0.,.3,.9999999999]:
        decisions = rl.random_decision(a,g,[2,1],[3,0],[9,0],[u,u])
        assert valid[0,decisions[0]] and decisions[1]==0


def test_running_reward_and_recovery_match_direct_replay():
    bg,k,initial,actions,groups = setup_case()
    w,_ = rl.train(7,bg,k,initial,actions,groups,np.zeros(6),np.ones(6),device="cpu",updates=2,batch_size=4)
    res = rl.rollout(w,bg,k,initial,actions,groups,mode="random",device="cpu",seed=873)
    draw = np.random.default_rng(873).random((12,8))
    for i,seq in enumerate(res["sequences"]):
        control = bg[i,100:].reshape(-1,100,6).copy()
        prev,prev2,rem = 0,0,rl.budget_units(12)
        for s,a in enumerate([*seq,0,0,0]):
            if s < 12:
                assert a==rl.random_decision(actions,groups,prev,prev2,rem,draw[s,i])[0]
                rem -= rl.units(actions)[a]
            wave = initial[a] if s==0 else k[prev,a]
            count = min(len(wave),len(control)-s)
            control[s:s+count] += wave[:count]
            prev2,prev=prev,a
        expected=control.sum(-1,dtype=float).std()
        assert expected==pytest.approx(res["rms_on_N"][i],abs=3e-6)
        assert rem>=0
    env = rl._Environment(np,bg,k,initial,actions,groups)
    res,cache = env.episode(w,np.arange(3),"sample",draw[:,:3])
    np.testing.assert_allclose(cache["rewards"].sum(0)*rl.VALUE_SCALE,res["gain_N"],atol=1e-5)
    assert np.all(rl.rollout(w,bg,k,initial,actions,groups,mode="off",device="cpu")["gain_N"]==0)


def test_sequential_portable_decision_equals_rollout_clock_and_feedback():
    bg,k,first,a,g = setup_case(8)
    for feedback in (True,False):
        w,trace = rl.train(123,bg,k,first,a,g,np.zeros(6),np.ones(6),device="cpu",updates=8,batch_size=8,feedback=feedback)
        assert trace[-1]["decisions"] == 8*8*8
        history=bg[:,:100]
        r=rl.rollout(w,bg,k,first,a,g,device="cpu",mode="feedback" if feedback else "clock")
        prev = np.zeros(len(bg),int)
        prev2=prev.copy()
        mass=np.full(len(bg),rl.budget_units(8))
        fut=np.zeros((len(bg),11,100,6),dtype=np.float32)
        for s in range(8):
            chosen=rl.decision(w,history,a,prev,prev2,mass,s,8,feedback=feedback)
            np.testing.assert_array_equal(chosen,r["sequences"][:,s])
            wave=first[chosen] if s==0 else k[prev,chosen]
            fut[:,s:s+len(k[0,0])] += wave
            history=bg[:,(s+1)*100:(s+2)*100]+fut[:,s]
            mass-=rl.units(a)[chosen]
            prev2,prev=prev,chosen
        assert np.any(w["actor"] != 0)


def test_prefix_cap_is_shared_by_training_greedy_and_random_decisions():
    slots = 100
    limit = (50, 40)
    bg, kernels, initial, actions, groups = setup_case(slots)
    kernels.fill(0)
    initial.fill(0)
    w = rl._new(17, len(actions), rl.group_prior(groups), np.zeros(6), np.ones(6), True)
    w["actor_bias"][1:3] = 8
    rng = np.random.default_rng(5)
    draws = rng.random((slots, len(bg)))
    env = rl._Environment(np, bg, kernels, initial, actions, groups, limit)
    sampled, _ = env.episode(w, np.arange(len(bg)), "sample", draws)
    assert (rl.units(actions)[sampled["sequences"][:, :50]].sum(1) <= 40).all()
    for mode in ("feedback", "random"):
        result = env.episode(w, np.arange(len(bg)), mode, draws)
        costs = rl.units(actions)[result["sequences"]]
        assert (costs[:, :50].sum(1) <= 40).all()
        assert (costs.sum(1) <= 80).all()
        prev = prev2 = np.zeros(len(bg), dtype=int)
        remaining = np.full(len(bg), 80)
        for s, expected in enumerate(result["sequences"].T):
            if mode == "feedback":
                history = bg[:, s*rl.TICKS:(s+1)*rl.TICKS]
                actual = rl.decision(w, history, actions, prev, prev2, remaining, s, slots, prefix_limit=limit)
            else:
                actual = rl.random_decision(actions, groups, prev, prev2, remaining, draws[s],
                                            step=s, slots=slots, prefix_limit=limit)
            np.testing.assert_array_equal(actual, expected)
            remaining -= rl.units(actions)[actual]
            prev2, prev = prev, actual
    first = rl.decision(w, bg[0,:100], actions, 0, 0, 40, 49, slots, prefix_limit=limit)
    second = rl.decision(w, bg[0,:100], actions, 0, 0, 40, 50, slots, prefix_limit=limit)
    assert first.item() == 0
    assert second.item() != 0


def test_undiscounted_gae_and_critic_target_for_both_lambdas():
    rewards = np.array([[2.], [-1.], [4.]], dtype=np.float32)
    values = np.array([[1.], [3.], [-2.]], dtype=np.float32)
    expected_full = np.array([[5.], [3.], [4.]]) - values
    expected_short = np.array([[3.46], [-.6], [6.]])
    np.testing.assert_allclose(rl._gae(np, rewards, values, 1.), expected_full, atol=1e-6)
    np.testing.assert_allclose(rl._gae(np, rewards, values, .9), expected_short, atol=1e-6)

    policy = np.full((3, 1, 2), .5)
    cache = dict(x=np.zeros((3, 1, 1)), h=values[..., None], p=policy, behavior=policy,
                 actions=np.zeros((3, 1), dtype=int), rewards=rewards)
    weights = dict(critic=np.ones(1), critic_bias=np.zeros(1), actor=np.zeros((1, 2)))
    for gae_lambda, expected in ((.9, expected_short), (1., expected_full)):
        gradient = rl._gradient(np, weights, cache, gae_lambda)
        np.testing.assert_allclose(gradient["critic_bias"], .5 * expected.mean(), atol=1e-6)


def test_uncapped_rollout_omits_balance_and_keeps_blowing_and_suction_available():
    slots = 100
    bg, kernels, initial, actions, groups = setup_case(slots)
    kernels.fill(0)
    initial.fill(0)
    actions[4,3] = -1.43
    args = (17, len(actions), rl.group_prior(groups), np.zeros(6), np.ones(6), True)
    capped = rl._new(*args)
    weights = rl._new(*args, uncapped=True)
    np.testing.assert_array_equal(weights["hidden"], capped["hidden"][:-1])
    assert weights["hidden"].shape[0] == 60 + len(actions) + 1
    weights["actor_bias"][[1,4]] = 10
    kwargs = dict(device="cpu", mode="feedback")
    with pytest.raises(ValueError, match="累计预算模式"):
        rl.rollout(weights, bg, kernels, initial, actions, groups, **kwargs)
    r = rl.rollout(weights, bg, kernels, initial, actions, groups, uncapped=True, **kwargs)
    expected = np.resize([1,1,4], slots)
    np.testing.assert_array_equal(r["sequences"], np.broadcast_to(expected, (len(bg),slots)))
    assert (rl.units(actions)[expected[:41]].sum() > 80)
    assert {1,4} <= set(expected[41:])
    np.testing.assert_allclose(r["blowing_mass_kg"], (expected == 1).sum()*.143)
    np.testing.assert_allclose(r["suction_mass_kg"], (expected == 4).sum()*.143)
    np.testing.assert_allclose(r["mass_kg"], 14.3)
    np.testing.assert_allclose(r["gain_N"], 0.)
    for step in (42, 83):
        history = bg[0,step*rl.TICKS:(step+1)*rl.TICKS]
        choice = rl.decision(weights, history, actions, expected[step-1], expected[step-2], None,
                             step, slots, uncapped=True)
        assert choice.item() == expected[step]
    assert rl.random_decision(actions, groups, 1, 1, None, .9999, uncapped=True).item() == 4
    with pytest.raises(ValueError, match="剩余额度"):
        rl.decision(weights, history, actions, 0, 0, 0, 83, slots, uncapped=True)
    with pytest.raises(ValueError, match="前段限额"):
        rl.rollout(weights, bg, kernels, initial, actions, groups, uncapped=True, prefix_limit=(50,40), **kwargs)

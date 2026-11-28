from types import SimpleNamespace

import numpy as np
import pytest

from flow_control.taskc import combo24_rl as rl


def example():
    rng = np.random.default_rng(41)
    bg = SimpleNamespace(before=rng.normal(size=(32,60)), during=rng.normal(size=(32,60)))
    groups = ["off","single","single","same","mixed"]
    prefix = rng.normal(size=(len(groups),60))
    rewards = rng.normal(scale=300., size=(32,len(groups)**2))
    return bg, groups, prefix, rewards


def test_initial_group_balance_and_sampled_mixture_gradient():
    bg, groups, _, _ = example()
    prior = rl.group_prior(groups)
    w = rl._init(713, 60, len(groups))
    x = bg.before[:3].astype(np.float32)
    _, p, behavior = rl._distribution(np, w, "first", x, prior)
    for name in rl.GROUPS:
        np.testing.assert_allclose(behavior[:,np.array(groups)==name].sum(1), .25, atol=1e-7)
    w["first_out_bias"] = np.array([.8,-.1,.3,-1.,.05], dtype=float)
    selected = np.array([1,3,0])
    advantage = np.array([.8,-.4,1.])
    _, p, behavior = rl._distribution(np, w, "first", x, prior)
    grad = rl._logit_gradient(np,p,behavior,selected,advantage).sum(axis=0)
    def objective():
        dist = rl._distribution(np,w,"first",x,prior)[2]
        return (np.log(dist[np.arange(len(x)),selected])*advantage).mean()
    for k in range(len(groups)):
        w["first_out_bias"][k] += .00001
        high = objective()
        w["first_out_bias"][k] -= .00002
        low = objective()
        w["first_out_bias"][k] += .00001
        assert grad[k] == pytest.approx((high-low)/.00002, abs=1e-7)


def test_same_scene_stream_and_random_fixed_candidate_uses_repeated_returns():
    bg, groups, prefix, rewards = example()
    pair = 7
    rewards[:,pair] = 5000.
    weights, trace = rl.train(33, bg, prefix, rewards, groups, np.zeros(6), np.ones(6),
                              feedback=False, device="cpu", updates=8, batch_size=64)
    fixed, audit = rl.matched_random(33, rewards, groups, updates=8, batch_size=64)
    assert fixed == pair and audit["selected_count"] >= 2 and audit["selected_mean_N"] == 5000.
    assert trace[-1]["episodes"] == audit["episodes"] == 512
    assert trace[-1]["background_sha256"] == audit["background_sha256"]
    no_future = SimpleNamespace(before=bg.before)
    decisions = rl.choose(weights, no_future, None, feedback=False, device="cpu")
    np.testing.assert_array_equal(decisions, rl.choose(weights, bg, prefix*10, feedback=False, device="cpu"))
    reversed_ids = np.arange(len(bg.before))[::-1]
    np.testing.assert_array_equal(decisions[reversed_ids],
        rl.choose(weights, bg, None, feedback=False, device="cpu", permutation=reversed_ids))


def test_feedback_policy_has_no_future_at_first_decision_and_learns_known_contextual_reward():
    bg, groups, prefix, _ = example()
    n = len(groups)
    ids = np.arange(len(bg.before))
    bg.before = np.zeros_like(bg.before)
    bg.during = np.broadcast_to(np.where(ids%2==0, -1., 1.)[:,None], bg.during.shape).copy()
    prefix.fill(0.)
    rewards = np.zeros((len(ids), n*n))
    desired = np.where(ids%2==0, 2, 3)
    rewards[ids, n+desired] = 4000.
    weights, _ = rl.train(17,bg,prefix,rewards,groups,np.zeros(6),np.ones(6),
                          feedback=True,device="cpu",updates=175,batch_size=96)
    received = rl.choose(weights,bg,prefix,feedback=True,device="cpu")
    np.testing.assert_array_equal(received//n, 1)
    np.testing.assert_array_equal(received%n, desired)
    perturbed = SimpleNamespace(before=bg.before, during=-bg.during)
    changed = rl.choose(weights,perturbed,prefix,feedback=True,device="cpu")
    np.testing.assert_array_equal(changed//n, received//n)
    assert np.all(changed%n != received%n)

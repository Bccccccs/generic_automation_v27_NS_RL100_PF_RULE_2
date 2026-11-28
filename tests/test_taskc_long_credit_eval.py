from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
from flow_control.cli import taskc_long_credit_eval as evaluate
from flow_control.taskc import long_rl


def test_frozen_credit_policies_have_the_same_total_budget_rule():
    actions = np.zeros((2,24))
    actions[1,0] = 1.43
    spec = SimpleNamespace(actions=actions)
    weights = long_rl._new(17,2,np.array([.5,.5]),np.zeros(6),np.ones(6),True)
    weights["actor_bias"][1] = 5
    history = np.zeros((1000,6))
    choose = evaluate.choose_policy(spec,weights)
    for step in (0,49,50,99):
        assert choose(history,0,0,2,step) == 1
        assert choose(history,0,0,1,step) == 0
        assert choose(history,1,1,2,step) == 0

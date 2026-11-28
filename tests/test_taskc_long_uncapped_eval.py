from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
from flow_control.cli import taskc_long_uncapped_eval as evaluate
from flow_control.taskc import long_rl


def test_uncapped_native_rollout_crosses_old_budget_and_keeps_hold_rule():
    actions = np.zeros((2,24))
    actions[1,0] = 1.43
    spec = SimpleNamespace(actions=actions,costs=long_rl.units(actions))
    weights = {}
    for mode in ("capped","uncapped"):
        weights[mode] = long_rl._new(17,2,np.array([.5,.5]),np.zeros(6),np.ones(6),True,
                                     uncapped=mode=="uncapped")
        weights[mode]["actor_bias"][1] = 5

    class Engine:
        def reset(self):
            pass

        def step(self, command):
            return np.zeros((evaluate.SLOT,6))

    bg = np.zeros((104*evaluate.SLOT,6))
    capped,_ = evaluate.drive(Engine(),bg,spec,weights,"capped")
    uncapped,_ = evaluate.drive(Engine(),bg,spec,weights,"uncapped")
    assert spec.costs[capped].sum()==80
    assert spec.costs[uncapped].sum()==134
    assert np.all(uncapped[2:100:3]==0)
    assert np.all(uncapped[100:]==0)

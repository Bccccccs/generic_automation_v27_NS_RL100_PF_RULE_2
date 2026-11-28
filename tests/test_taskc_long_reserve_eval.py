from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
from flow_control.cli import taskc_long_reserve_eval as ev
from flow_control.taskc import long_rl


def test_reserve_cap_only_blocks_first_fifty_slots():
    actions = np.zeros((2,24))
    actions[1,0] = 1.43
    spec = SimpleNamespace(actions=actions)
    weights = long_rl._new(17,2,np.array([.5,.5]),np.zeros(6),np.ones(6),True)
    weights["actor_bias"][1] = 5
    free = ev.choose_policy(spec,weights,"free")
    reserve = ev.choose_policy(spec,weights,"reserve")
    history = np.zeros((1000,6))
    assert free(history,0,0,40,49) == 1
    assert reserve(history,0,0,40,49) == 0
    assert reserve(history,0,0,40,50) == 1
    assert reserve(history,0,0,0,99) == 0

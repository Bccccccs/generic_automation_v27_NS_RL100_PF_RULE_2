import numpy as np
import pytest

pytest.importorskip("torch")
from flow_control.cli import taskc_long_native_eval as evaluate


def test_closed_loop_observes_last_controlled_block_and_keeps_recovery_state():
    slots = 5
    step = evaluate.SLOT
    background = np.broadcast_to(np.arange(slots+1+evaluate.TAIL)[:,None,None],
                                 (slots+1+evaluate.TAIL,step,6)).reshape(-1,6)
    actions = np.zeros((3,24))
    actions[1:,0] = [.715,-.715]
    costs = np.array([0,1,1])
    wanted = [1,1,0,2,2]
    expected_history = [0.,2.,4.,5.,5.]
    expected_previous = [(0,0),(1,0),(1,1),(0,1),(2,0)]
    expected_remaining = [4,3,2,2,1]

    class Engine:
        def reset(self):
            self.state = 0

        def step(self, command):
            self.state += np.sign(command[0])
            return np.full((step,6),self.state)

    def controller(history, previous, previous2, remaining, slot):
        np.testing.assert_array_equal(history,expected_history[slot])
        assert (previous,previous2) == expected_previous[slot]
        assert remaining == expected_remaining[slot]
        return wanted[slot]

    ids,increment = evaluate.closed_loop(Engine(),background,slots,controller,actions,costs)
    np.testing.assert_array_equal(ids,[1,1,0,2,2,0,0,0])
    np.testing.assert_array_equal(increment[::step,0],[1,2,2,1,0,0,0,0])


def test_limits_continuity_by_port_and_level_across_action_ids():
    actions = np.zeros((4,24))
    actions[1,0] = actions[2,0] = .715
    actions[2,1] = .715
    actions[3,0] = -.715
    costs = np.array([0,1,2,1])
    with pytest.raises(ValueError,match="连续超过"):
        evaluate.check_command(actions,costs,1,2,1,3)
    with pytest.raises(ValueError,match="剩余气量"):
        evaluate.check_command(actions,costs,3,2,1,0)
    evaluate.check_command(actions,costs,3,2,1,1)


def test_timing_pairs_keep_command_masses_and_score_target_background():
    off = np.array([[3,-3,3,-3],[5,5,-5,-5],[1,-1,-1,1]],dtype=float)
    delta = -.5*off
    rows,by_episode = evaluate.timing_pairs(off,delta,"local",[.5,.7,.8])
    assert len(rows)==9 and sum(r["matched"] for r in rows)==3
    for row in rows:
        i,j = row["background_episode"],row["command_episode"]
        assert row["mass_kg"] == [.5,.7,.8][j]
        assert row["controlled_rms_N"] == np.std(off[i]+delta[j])
    assert all(r["diff_N"]>0 for r in by_episode)

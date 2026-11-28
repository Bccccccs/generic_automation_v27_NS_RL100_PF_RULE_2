import numpy as np
import pytest

pytest.importorskip("torch")
from flow_control.taskc import combo24_bank, port_duration_bank as bank, port_duration_rl as rl
from flow_control.taskc import variable_flow_bank as flow


def setup():
    catalogue, _, labels = combo24_bank.catalog()
    sample = [0, 4, 100, 99]
    commands = catalogue[sample]
    groups = [labels[i] for i in sample]
    routes = np.vstack((np.zeros(24), flow.MAX_FLOW*np.eye(24), commands[2:]))
    profiles = dict(
        routes=routes, action_route=np.array([0, 1, 25, 26]), action_scale=np.array([0., 1., 0., 0.]),
        on=np.zeros((1, flow.HOLD+1, flow.TICKS, 6), dtype=np.float32),
        release=np.zeros((1, flow.HOLD, flow.TAIL, flow.TICKS, 6), dtype=np.float32),
        mapping=np.zeros((len(routes), len(flow.GRID)), dtype=np.int32),
        attenuation=np.ones((flow.TAIL, flow.TICKS, 6), dtype=np.float32),
    )
    backgrounds = np.random.default_rng(7).normal(size=(2, (8+rl.TAIL+1)*rl.TICKS, 6)).astype(np.float32)
    return commands, groups, profiles, backgrounds


def test_hold_duration_is_committed_and_clipped_to_remaining_time():
    commands, groups, profiles, backgrounds = setup()
    weights = rl.initial(17, groups, np.zeros(6), np.ones(6))
    weights["actor_bias"][1] = 15.
    weights["duration_bias"][-1] = 20.
    env = rl.Environment(np, backgrounds, commands, profiles)
    scores = env.episode(weights, np.arange(len(backgrounds)))
    np.testing.assert_array_equal(scores["actions"], np.ones((2, 8)))
    np.testing.assert_array_equal(scores["durations"], [[7, 0, 0, 0, 0, 0, 0, 1]] * 2)
    assert rl.decision(weights, backgrounds[0, :100], commands, 1, 7, 8) == (1, 1)
    np.testing.assert_allclose(scores["gain"], 0.)


def test_training_samples_all_legal_shapes_and_checkpoints(tmp_path):
    commands, groups, profiles, backgrounds = setup()
    completed = []
    args = (17, groups, np.zeros(6), np.ones(6), backgrounds, backgrounds, commands, profiles, "cpu")
    record = lambda *values: completed.append(values)
    rl.train(*args, (1,), 2, record, lambda *progress: None)
    assert completed[0][0] == 1
    assert completed[0][4]["coverage"].sum() >= 4
    rl.train(*args, (2,), 2, record, lambda *progress: None, completed[0][4])
    assert completed[1][0] == 2
    assert (completed[1][4]["coverage"] >= completed[0][4]["coverage"]).all()


def test_shortlist_preserves_all_singles_and_balances_pair_classes():
    commands, _, groups = combo24_bank.catalog()
    scores = np.zeros((len(commands), len(bank.DURATIONS), 1, 2))
    kept = bank.shortlist(commands, groups, scores, commands[[100, 200]])
    assert {0, 100, 200}.issubset(kept)
    assert len(set(kept)) == 193
    labels = np.asarray(groups)[kept]
    assert list(np.unique(labels, return_counts=True)[1]) == [48, 1, 48, 96]

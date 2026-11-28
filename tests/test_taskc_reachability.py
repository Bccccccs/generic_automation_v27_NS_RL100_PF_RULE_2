from types import SimpleNamespace

import numpy as np
import pytest

from flow_control.cli.taskc_reachability import (
    BudgetExhausted, atomic_json, reserve_trial, restore_cases, save_case, train_candidates,
)
from flow_control.taskc.environment import LinearROM
from flow_control.taskc.reachability import (
    COLUMNS, evaluate_start, pareto, replay, sequence_id, sequences,
)


def test_complete_catalog_and_pareto_with_equal_objectives():
    catalog = sequences()
    assert catalog.shape == (28561, 4)
    np.testing.assert_array_equal([sequence_id(row) for row in catalog], np.arange(len(catalog)))
    mean = np.array([-1, 0, 0, 0, 1, 2, 3, 1])
    rms = np.array([5, 4, 4, 6, 4, 0, 0, 2])
    np.testing.assert_array_equal(pareto(mean, rms), [0, 1, 2, 7, 5])


def test_fast_metrics_vs_real_episode_with_affine_bias_and_nonzero_historical_flow():
    dt = .00100000000000009
    coupling = .2 * np.eye(6)
    coupling[0, 5] = .1
    model = LinearROM([coupling], [np.eye(6), -.3 * np.eye(6)],
                      [3, -2, 5, -4, 6, -7], dt)
    times = np.arange(1603) * dt
    reference = np.sin(13 * times[:, None] + np.arange(6)) * np.arange(1, 7)
    history = np.zeros((len(times), 6))
    history[:2, 0] = 1.43
    data = SimpleNamespace(
        model=model, na=1, nb=2, steps=1600, times=times, reference=reference,
        y=np.tile(np.arange(6), (len(times), 1)), u=history,
        obs_mean=np.zeros(24), obs_scale=np.ones(24),
        reward_config=dict(mean_mode="minimize_upward_mean", upward_sign=1, mean_reference_N=-11,
                           mean_scale_N=21, rms_scale_N=30, mean_weight=1.2, rms_weight=.8),
        config=dict(episode_slots=4, gas_weight_per_kg=.05, switch_weight_per_component=.001),
    )
    catalog = sequences()
    values, frontier, summary, audit = evaluate_start(
        data, 2, catalog, {}, {}, {}, lambda: None, batch_size=317,
    )
    assert len(values) == 28561
    assert np.all(np.isfinite(values))
    assert summary["initial_flow_kg_s"] == [1.43, 0, 0, 0, 0, 0]
    assert sum("high_single" in record["tags"] for record in audit) == 24
    assert sum("low_single" in record["tags"] for record in audit) == 24
    assert sum("random" in record["tags"] for record in audit) == 8
    assert all(record["passed"] for record in audit)
    assert values[0, COLUMNS.index("switches")] == 1  # historical jet shuts off
    assert values[sequence_id([1, 0, 0, 0]), COLUMNS.index("switches")] == 1
    assert values[sequence_id([3, 0, 0, 0]), COLUMNS.index("switches")] == 3
    episode, direct, _ = replay(data, 2, actions=[2, 7, 7, 12])
    logs = episode.env.logs
    np.testing.assert_array_equal(
        np.flatnonzero([any(row["command"]) for row in logs]),
        np.r_[0:100, 400:500, 800:900, 1200:1300],
    )
    widths = np.array([row["end"] - row["start"] for row in logs])
    total = np.array([sum(row["forces"]) for row in logs])
    mean = np.average(total, weights=widths)
    expected_rms = np.sqrt(np.average((total - mean)**2, weights=widths))
    row = values[sequence_id(direct["actions"])]
    assert row[0] == pytest.approx(mean, abs=1e-10)
    assert row[1] == pytest.approx(expected_rms, abs=1e-10)
    expected_gas = sum(width * sum(log["actual"]) for width, log in zip(widths, logs))
    assert row[2] == pytest.approx(expected_gas, abs=1e-12)
    assert row[6] == pytest.approx(direct["return_sum"], abs=1e-10)
    assert summary["nojet_CFD_reference"]["six_report_sum"]["mean"] != summary["all_off_ROM"]["mean_N"]
    assert np.all(np.diff(values[frontier, -1]) <= 0)


def test_checkpoint_commit_timeout_and_resume_keep_original_evidence(tmp_path):
    source, destination = reserve_trial(tmp_path), reserve_trial(tmp_path)
    assert source != destination
    for root in (source, destination):
        (root / "train").mkdir()
    splits = {"train": [200, 300]}
    contract = {key: {} for key in (
        "input_sha256", "source_sha256", "sequence_columns", "actions",
        "historical_data_contract", "numerical_tolerance_N", "random_seed",
    )}
    atomic_json(source / "contract.json", contract)
    values = np.zeros((1, len(COLUMNS)))
    result = values, np.array([0]), {"start_index": 200}, [{"passed": True}]
    save_case(source / "train/200", result, lambda: None)

    def cutoff():
        raise BudgetExhausted

    with pytest.raises(BudgetExhausted):
        save_case(source / "train/300", result, cutoff)
    assert list((source / "train").iterdir()) == [source / "train/200"]
    restore_cases(source, destination, splits, contract)
    old = source / "train/200/summary.json"
    new = destination / "train/200/summary.json"
    assert old.read_bytes() == new.read_bytes()
    assert old.stat().st_ino != new.stat().st_ino

    old.write_text("corrupted")
    with pytest.raises(ValueError, match="Checkpoint hash mismatch"):
        restore_cases(source, destination, splits, contract)


def test_training_candidate_selection_does_not_use_development(tmp_path):
    actions = sequences()[:3]
    for start in (200, 300):
        dest = tmp_path / "train" / str(start)
        dest.mkdir(parents=True)
        values = np.zeros((3, len(COLUMNS)))
        values[:, 6] = [2., 1., 3.]
        values[1, -2:] = [-1., -2.]
        values[2, -2:] = [-1., 1.]
        np.savez(dest / "sequences.npz", values=values)
    (tmp_path / "development").write_text("development access forbidden")
    assert train_candidates(tmp_path, [200, 300], actions, lambda: None) == {
        "best_average_return": 2, "most_double_improvement_starts": 1,
    }

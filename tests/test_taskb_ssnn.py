"""Task B 六区开环推理与数据放行回归。"""

import csv
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from flow_control import taskb_ssnn_data as published
from flow_control.cli import taskb_ssnn as cli
from flow_control.cli import taskb_ssnn_provisional as provisional
from flow_control.rom import taskb_ssnn as models
from flow_control.rom import taskb_ssnn_data as data


def schedule(path, u, dt=data.SOLVER_DT):
    times = data.model_times(len(u), dt)
    data.write_csv(path, ("t_start", "t_end", *data.COMMANDS), np.column_stack((times - dt, times, u)))
    return path


def test_native_signed_command_alignment(tmp_path):
    u = np.zeros((30, 6))
    u[:10, 0] = -1.43
    u[10:20, [2, 3]] = 1.43
    path = schedule(tmp_path / "native.csv", u)
    np.testing.assert_array_equal(data.read_commands(path, data.SOLVER_DT), u)
    np.testing.assert_array_equal(data.read_commands(path, data.DT), u[::10])
    u[21, 5] = -0.715
    schedule(path, u)
    np.testing.assert_array_equal(data.read_commands(path, data.SOLVER_DT), u)
    with pytest.raises(ValueError, match="网格"):
        data.read_commands(path, data.DT)
    times = data.model_times(len(u), data.SOLVER_DT)
    data.write_csv(path, ("t_start", "t_end", *data.COMMANDS, "cmd_massflow_01"),
                   np.column_stack((times - data.SOLVER_DT, times, u, np.ones(len(u)))))
    with pytest.raises(ValueError, match="六路之外"):
        data.read_commands(path, data.SOLVER_DT)


def write_manifest(path, rows, fields=None):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def released_fixture(tmp_path):
    dt = data.SOLVER_DT
    times = data.model_times(8, dt)
    reference = np.arange(48.0).reshape(8, 6) - 23
    ref_path = tmp_path / "reference_fz.csv"
    data.write_csv(ref_path, ("physical_time", *data.FORCES), np.column_stack((times, reference)))
    mask = np.array([False, False, True, True, True])
    rows = []
    for case_id, split, mirror in (
        ("train", "train", "train_masked"), ("train_masked", "train", "train"),
        ("development", "development", "fully_masked"), ("fully_masked", "development", "development"),
        ("sealed", "sealed", "sealed_mirror"), ("sealed_mirror", "sealed", "sealed"),
    ):
        path = tmp_path / split / f"{case_id}.npz"
        digest = "must-not-read"
        case_mask = np.zeros_like(mask) if case_id in ("train_masked", "fully_masked") else mask
        if split != "sealed":
            path.parent.mkdir(exist_ok=True)
            u = np.ones((5, 6))
            np.savez(path, t_start_s=times[:5] - dt, t_end_s=times[:5], u_cmd_kg_s=u,
                     u_actual_kg_s=u, fz_n=reference[:5] + 2, reference_fz_n=reference[:5],
                     delta_fz_n=2 * u, loss_mask=case_mask)
            digest = data.sha256(path)
        rows.append({"case_id": case_id, "kind": "single", "family_id": f"family_{split}",
                     "split": split, "family_split": split, "mirror_id": mirror,
                     "prefix_masked_steps": int((~case_mask).sum()), "scored_steps": int(case_mask.sum()),
                     "scientific_status": "released", "planned_end_s": times[-1],
                     "npz_native": str(path.relative_to(tmp_path)), "npz_native_sha256": digest})
    write_manifest(tmp_path / "dataset_manifest.csv", rows)
    split_path = tmp_path / "split_manifest.csv"
    write_manifest(split_path, rows, published.SPLIT_FIELDS)
    contract = {
        "schema_version": published.SCHEMA,
        "split_manifest_file": published.SPLIT_MANIFEST,
        "status": "released",
        "available_dt_s": [dt],
        "initial_time_s": 0.6,
        "input_columns": [f"J{j:02d}" for j in data.JETS],
        "output_columns": list(data.FORCES),
        "reference_sha256": data.sha256(ref_path),
        "split_manifest_sha256": data.sha256(split_path),
    }
    cli.write_json(tmp_path / "data_contract.json", contract)
    return rows, contract, reference, mask


def test_released_loader_never_opens_sealed_payload(tmp_path, released_fixture):
    _, contract, reference, mask = released_fixture
    cases, loaded_ref, receipts = data.load_released_dataset(tmp_path, data.SOLVER_DT)
    assert [(case.case_id, case.split, case.family_id) for case in cases] == [
        ("train", "train", "family_train"), ("train_masked", "train", "family_train"),
        ("development", "dev", "family_development"), ("fully_masked", "dev", "family_development"),
    ]
    np.testing.assert_array_equal(cases[2].mask, mask)
    np.testing.assert_array_equal(loaded_ref, reference)
    assert receipts["split_manifest"]["sha256"] == contract["split_manifest_sha256"]
    assert all("/sealed/" not in name for name in receipts["inputs"])
    cli.write_json(tmp_path / "data_contract.json", {**contract, "status": "provisional_development"})
    with pytest.raises(ValueError, match="尚未正式放行"):
        data.load_released_dataset(tmp_path, data.SOLVER_DT)


@pytest.mark.parametrize("defect, message", [
    ("missing_hash", "缺少 A 发布"),
    ("wrong_hash", "SHA-256"),
    ("family_mismatch", "disagree on family_id"),
    ("missing_case", "different case_id sets"),
    ("duplicate_case", "duplicate case_id"),
    ("sealed_family_leak", "cross-split family"),
    ("missing_payload", "实际加载工况不一致"),
])
def test_released_split_rejects_bad_publication(tmp_path, released_fixture, defect, message):
    rows, contract, _, _ = released_fixture
    split_path = tmp_path / "split_manifest.csv"
    if defect == "missing_hash":
        del contract["split_manifest_sha256"]
    elif defect == "wrong_hash":
        split_path.write_text(split_path.read_text() + "\n")
    elif defect == "missing_payload":
        rows[0]["npz_native"] = ""
        write_manifest(tmp_path / "dataset_manifest.csv", rows)
    else:
        if defect == "family_mismatch":
            rows[0]["family_id"] = "different_family"
        elif defect == "missing_case":
            rows.pop()
        elif defect == "duplicate_case":
            rows.append(rows[0])
        else:
            for row in rows[-2:]:
                row["family_id"] = rows[0]["family_id"]
            write_manifest(tmp_path / "dataset_manifest.csv", rows)
        write_manifest(split_path, rows, published.SPLIT_FIELDS)
        contract["split_manifest_sha256"] = data.sha256(split_path)
    cli.write_json(tmp_path / "data_contract.json", contract)
    with pytest.raises(ValueError, match=message):
        data.load_released_dataset(tmp_path, data.SOLVER_DT)


def test_provisional_replay_refuses_existing_output_before_reading_data(tmp_path, capsys):
    out = tmp_path / "trial06"
    out.mkdir()
    sentinel = out / "freeze_manifest.json"
    sentinel.write_text("frozen receipt")
    sentinel_hash = data.sha256(sentinel)
    alias = tmp_path / "trial06_alias"
    alias.symlink_to(out, target_is_directory=True)
    for dest in (out, alias):
        with pytest.raises(SystemExit) as err:
            provisional.main(["--data-dir", str(tmp_path / "missing"), "--output-dir", str(dest)])
        assert err.value.code == 2
        assert "输出目录已存在" in capsys.readouterr().err
        assert list(out.iterdir()) == [sentinel]
        assert data.sha256(sentinel) == sentinel_hash


def test_formal_freeze_binds_used_cases_and_published_split(tmp_path, released_fixture, monkeypatch):
    _, contract, _, _ = released_fixture
    out = tmp_path / "model"
    stride = data.STRIDE
    taps = len(models.delays(stride))
    monkeypatch.setattr(models, "fit_arx", lambda *args: (np.zeros(((taps + models.OUTPUT_LAGS) * 6, 6)), {}))
    monkeypatch.setattr(models, "fit_pulses", lambda *args: np.zeros((taps * 12, 6)))

    def fit_stub(train, target, dev, dev_target, *, size, seed, **kwargs):
        assert len(train) == len(target) == len(dev) == len(dev_target) == 1
        state = models.StateSpaceNN(size, 1 / stride).state_dict()
        return state, {"state_size": size, "seed": seed, "best_epoch": 1, "dev_normalized_rmse": 0.0}

    monkeypatch.setattr(models, "fit_ssnn", fit_stub)
    assert cli.train_main(["--data-dir", str(tmp_path), "--output-dir", str(out)]) == 0
    freeze = json.loads((out / "freeze_manifest.json").read_text())
    assert freeze["status"] == "TRAIN_DEV_FROZEN"
    assert freeze["dataset"]["split_manifest"] == {
        "path": str(tmp_path / "split_manifest.csv"), "sha256": contract["split_manifest_sha256"],
    }
    assert freeze["dataset"]["participation"] == {
        "fit": [{"case_id": "train", "family_id": "family_train", "scored_steps": 3}],
        "selection": [{"case_id": "development", "family_id": "family_development", "scored_steps": 3}],
    }


def frozen_fixture(tmp_path, kind):
    dt = data.SOLVER_DT
    directory = tmp_path / "frozen"
    directory.mkdir()
    ref = np.arange(120.0).reshape(20, 6)
    data.write_csv(directory / "off_reference.csv", ("physical_time", *data.FORCES),
                   np.column_stack((data.model_times(len(ref), dt), ref)))
    metadata = {"dt_s": dt, "input_scale_kg_s": [1] * 6, "output_scale_n": [1] * 6,
                "flow_retention": np.zeros((6, 2)).tolist(), "flow_gain": np.ones((6, 2)).tolist()}
    cli.write_json(directory / "preprocessing.json", metadata)
    taps = len(models.delays(data.STRIDE))
    if kind == "ssnn":
        torch.manual_seed(17)
        weight_file = "model.pt"
        torch.save(models.StateSpaceNN(8, dt / data.DT).state_dict(), directory / weight_file)
    else:
        weight_file = f"{kind}.npy"
        width = (taps + models.OUTPUT_LAGS) * 6 if kind == "arx" else taps * 12
        values = np.zeros((width, 6))
        values[:6] = np.eye(6)
        np.save(directory / weight_file, values)
    names = (weight_file, "off_reference.csv", "preprocessing.json")
    cli.write_json(directory / "freeze_manifest.json", {
        "schema": "taskB_ssnn_freeze_v1", "contract": {"dt_s": dt}, "state_size": 8,
        "models": {kind: weight_file}, "files": {name: data.sha256(directory / name) for name in names},
    })
    return directory, ref


@pytest.mark.parametrize("kind", cli.MODELS)
def test_reloaded_models_are_zero_at_off_and_causal_at_switch(tmp_path, kind):
    directory, reference = frozen_fixture(tmp_path, kind)
    actions = np.zeros((20, 6))
    actions[:5, 0] = -1.43
    actions[5:10, [1, 2]] = 1.43
    actions[10:12, 1] = -0.715
    predictions = {}
    for name, u in (("off", actions * 0), ("switch", actions), ("prefix", actions[:10])):
        output = tmp_path / name
        cli.run_predict(directory, kind, schedule(tmp_path / f"{name}.csv", u), output)
        track = data.read_csv(output / "predictions.csv", ("physical_time", *data.DELTAS, *data.FORCES))
        np.testing.assert_allclose(track[:, 7:], reference[:len(u)] + track[:, 1:7], atol=1e-12)
        predictions[name] = track[:, 1:7]
    np.testing.assert_array_equal(predictions["off"], 0)
    np.testing.assert_allclose(predictions["switch"][:10], predictions["prefix"], atol=1e-10, rtol=0)
    assert np.any(predictions["switch"][:5] != 0)
    (directory / "preprocessing.json").write_text("{}")
    with pytest.raises(ValueError, match="指纹"):
        cli.run_predict(directory, kind, tmp_path / "off.csv", tmp_path / "tampered")


def test_pulse_baseline_adds_signed_single_responses():
    stride = data.STRIDE
    a, b = np.zeros((150, 6)), np.zeros((150, 6))
    a[10:40, 0], b[12:45, 3] = -1.43, 0.715
    weights = np.random.default_rng(17).standard_normal((len(models.delays(stride)) * 12, 6))
    pred = lambda x: models.predict_normalized("pulse", weights, x, stride)
    np.testing.assert_allclose(pred(a + b), pred(a) + pred(b), atol=1e-12, rtol=0)


def test_native_training_with_masked_prefix():
    torch.set_num_threads(1)
    rng = np.random.default_rng(43)
    commands = [rng.normal(size=(1050, 6)), rng.normal(size=(23, 6))]
    targets = [models.low_pass(u, np.asarray(0.93)) for u in commands]
    masks = [np.arange(len(u)) >= 5 for u in commands]
    weights, trial = models.fit_ssnn(commands, targets, commands, targets, train_masks=masks,
                                     dev_masks=masks, size=8, seed=43, epochs=1, dt_ratio=0.1)
    assert weights["hidden.weight"].shape == (32, 14)
    assert trial["best_epoch"] == 1
    assert np.isfinite(trial["dev_normalized_rmse"])

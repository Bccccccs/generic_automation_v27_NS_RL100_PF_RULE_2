import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from flow_control.cli import taskb_background as bg


def test_only_requested_reference_endpoints_are_parsed_and_the_hash_is_checked(tmp_path):
    f = tmp_path / "reference_fz.csv"
    f.write_text("physical_time," + ",".join(bg.FORCES) + "\n"
                 + "0.6009,bad,bad,bad,bad,bad,bad\n"
                 + "0.601,1,2,3,4,5,6\n0.602,7,8,9,10,11,12\n")
    contract = dict(output_columns=bg.FORCES, native_dt_s=.0001, reference="taskB_reference_long",
                    reference_file=f.name, reference_sha256=bg.sha256(f))
    (tmp_path / "data_contract.json").write_text(json.dumps(contract))
    obs = bg.load_samples(tmp_path, {601, 602})
    np.testing.assert_array_equal(bg.window(obs, 602, 2), np.arange(1, 13).reshape(2, 6))
    with pytest.raises(ValueError, match="缺少"):
        bg.load_samples(tmp_path, {603})
    f.write_text(f.read_text() + "\n")
    with pytest.raises(ValueError, match="指纹"):
        bg.load_samples(tmp_path, {601})


def test_background_forecast_time_order_and_freeze(monkeypatch, tmp_path):
    # A small independent reference fits with the same public contract in a shorter window.
    monkeypatch.setattr(bg, "PAST", 4)
    monkeypatch.setattr(bg, "FUTURE", 12)
    monkeypatch.setattr(bg, "COMPONENTS", 4)
    monkeypatch.setattr(bg, "TRAIN_FIRST", 1)
    monkeypatch.setattr(bg, "TRAIN_LAST", 62)
    monkeypatch.setattr(bg, "TEST_STARTS", (70, 82))
    monkeypatch.setattr(bg, "WINDOWS", ((0, 3), (3, 12), (0, 12)))
    reference = tmp_path / "reference_fz.csv"
    reference.write_text("physical_time," + ",".join(bg.FORCES) + "\n" + "\n".join(
        ",".join([f"{k / 1000:.3f}", *[str(np.sin(k/7 + j/9)) for j in range(6)]]) for k in range(1, 95)))
    (tmp_path / "data_contract.json").write_text(json.dumps(dict(reference="taskB_reference_long",
        output_columns=bg.FORCES, native_dt_s=.0001, reference_file=reference.name, reference_sha256=bg.sha256(reference))))
    out = tmp_path / "model"
    accessed = []
    original = bg.load_samples
    def traced(data, ticks):
        accessed.append(ticks)
        return original(data, ticks)
    monkeypatch.setattr(bg, "load_samples", traced)
    bg.fit(tmp_path, out)
    assert accessed == [set(range(1, 63)), set(range(67, 71)) | set(range(79, 83))]
    with np.load(out / "from_70ms.npz") as frozen:
        np.testing.assert_array_equal(frozen["persistence"], np.tile(frozen["history"][-1], (12, 1)))
        assert frozen["neural"].shape == (12, 6) and np.isfinite(frozen["ridge"]).all()
    bg.score(tmp_path, out)
    assert accessed[-1] == set(range(71, 95))
    assert (out / "scoring_complete.json").is_file()
    with (out / "from_82ms.npz").open("ab") as packet:
        packet.write(b"x")
    with pytest.raises(ValueError, match="预测内容"):
        bg.score(tmp_path, out)

import json

import numpy as np
import pytest

pytest.importorskip("torch")
from flow_control.cli import taskc_long_feedback as run


def test_slate_rejects_group_mismatch(tmp_path):
    actions, labels, groups = run.combo24_bank.catalog()
    ids = [0, *range(1, 97, 4), *range(97, 120)]
    slate = dict(commands=actions[ids].tolist(), labels=[labels[i] for i in ids],
                 groups=[groups[i] for i in ids], indices=ids)
    path = tmp_path / "slate.json"
    path.write_text(json.dumps(slate))
    got, _ = run.read_slate(path)
    np.testing.assert_array_equal(got, actions[ids])
    slate["groups"][1] = "mixed"
    path.write_text(json.dumps(slate))
    with pytest.raises(ValueError, match="类型"):
        run.read_slate(path)


def test_rollout_receipt_reconstructs_mass_and_per_port_hold():
    actions = np.zeros((3,24))
    actions[1:,:2] = [[.715,.715],[.715,-.715]]
    bg = np.ones((1,10400,6), dtype=np.float32)
    bg[:,:100] *= 9
    seq = np.zeros((1,100), dtype=int)
    seq[0,:3] = [1,2,0]
    r = dict(sequences=seq, gain_N=np.zeros(1), rms_off_N=np.zeros(1),
             rms_on_N=np.zeros(1), mass_kg=np.array([.286]))
    run.audit_rollout(r, bg, actions)
    r["mass_kg"] += .01
    with pytest.raises(AssertionError):
        run.audit_rollout(r, bg, actions)
    seq[0,2] = 2
    r["mass_kg"][:] = .429
    with pytest.raises(ValueError, match="连续"):
        run.audit_rollout(r, bg, actions)
    seq[0,:] = np.resize([1,2,0],100)
    with pytest.raises(ValueError, match="预算"):
        run.audit_rollout(r, bg, actions)


def test_final_bank_generated_only_after_policy_lock_and_fresh_directory_required(tmp_path, monkeypatch):
    model = tmp_path / "model"
    out = tmp_path / "previous"
    out.mkdir()
    marker = out / "state.json"
    marker.write_text("prior")
    with pytest.raises(FileExistsError):
        run.main(["--out", str(out), "--model", str(model)])
    assert marker.read_text() == "prior"
    events = []
    out = tmp_path / "fresh"
    monkeypatch.setattr(run, "register", lambda *a: (np.zeros((10,6)), np.zeros((1,24)), ["off"]))
    monkeypatch.setattr(run, "make_background", lambda d,t,split: events.append(split))
    monkeypatch.setattr(run, "build_bank", lambda *a: (None,None))
    monkeypatch.setattr(run, "freeze", lambda *a: events.append("freeze") or {"selected": {}})
    class EndOfTest(Exception):
        pass
    def score(*args):
        assert args[-1] == {"selected": {}}
        events.append("final")
        raise EndOfTest()
    monkeypatch.setattr(run, "score", score)
    import sys
    from types import SimpleNamespace
    runtime = SimpleNamespace(getDeviceProperties=lambda d: {"name": b"test"})
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(__version__="stub", cuda=SimpleNamespace(runtime=runtime)))
    with pytest.raises(EndOfTest):
        run.main(["--out", str(out), "--model", str(model)])
    assert events == ["train", "selection", "freeze", "final"]
    status = json.loads((out / "state.json").read_text())
    assert status["stage"] == "FAILED"
    assert "EndOfTest" in status["traceback"]


@pytest.mark.parametrize("paired", [False, True])
def test_local_kernel_drives_long_training_and_selection(tmp_path, monkeypatch, paired):
    from flow_control.cli import taskc_long_reserve

    out = tmp_path / "out"
    out.mkdir()
    (out / "experiment.json").write_text(json.dumps({"train_model": run.TRAIN_MODEL}))
    for split in ("train", "selection"):
        np.save(out / f"background_{split}.npy", np.zeros((1, 1, 6)))
    np.savez(out / "response_bank.npz", kernels_attention64=[1.0], initial_attention64=[2.0],
             kernels_local=[3.0], initial_local=[4.0])
    monkeypatch.setattr(run, "SEEDS", (17,))
    monkeypatch.setattr(run, "read_slate", lambda path: (np.zeros((1, 24)), ["off"]))
    monkeypatch.setattr(run, "audit_rollout", lambda *args, **kwargs: None)
    monkeypatch.setattr(taskc_long_reserve, "usage", lambda *args: (np.zeros(1), np.zeros(1)))

    def train(seed, background, kernel, initial, *args, **kwargs):
        np.testing.assert_array_equal(kernel, [3.0])
        np.testing.assert_array_equal(initial, [4.0])
        return {"weight": np.zeros(1)}, [dict(
            decisions=run.UPDATES * run.BATCH * run.SLOTS, background_sha256="stub")]

    def rollout(weights, background, kernel, *args, **kwargs):
        return {"gain_N": kernel}

    monkeypatch.setattr(run.long_rl, "train", train)
    monkeypatch.setattr(run.long_rl, "rollout", rollout)
    if paired:
        entries, _ = taskc_long_reserve.fit_group(out, out, "free", None, 0, None, None, seeds=(17,))
    else:
        entries, _ = run.fit_mode(out, "feedback", 0, None, None)

    assert entries[0]["selection_mean_N"] == {"attention64": 1.0, "local": 3.0}
    assert entries[0]["selection_N"] == 3.0

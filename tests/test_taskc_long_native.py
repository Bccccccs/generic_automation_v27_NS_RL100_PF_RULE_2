import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from flow_control.rom import taskb_deep24 as deep
from flow_control.rom.taskb_ssnn_data import sha256
from flow_control.taskc.long_native import NativeRollout, predict_full, SLOT
from test_taskb_spatial_refine import small_model


@pytest.fixture
def bundle(tmp_path):
    torch.set_num_threads(1)
    model = small_model()
    model.save(tmp_path/"anchor.pt")
    (tmp_path/"fit_contract.json").write_text("{}")
    torch.manual_seed(28)
    head = deep.ResidualHead("attention64").eval()
    with torch.no_grad():
        head.readout[-1].weight.normal_(std=.035)
    anchor = sha256(tmp_path/"anchor.pt")
    deep.save_head(tmp_path/"attention64.pt",head,"attention64",anchor)
    (tmp_path/"model_lock.json").write_text(json.dumps(dict(architecture=deep.FORMAT,
        anchor_sha256=anchor,fit_contract_sha256=sha256(tmp_path/"fit_contract.json"),
        heads={"attention64":{"file_sha256":sha256(tmp_path/"attention64.pt")}})))
    return tmp_path


@pytest.mark.parametrize("model", ["local","attention64"])
def test_streaming_long_holds_reversals_overlaps_and_missing_first_pulse(bundle,model):
    targets = np.zeros((15,24))
    targets[1:6,4] = 1.43
    targets[2:9,9] = -.715
    targets[3:6,6] = 1.43
    targets[6:9,4] = -1.43
    targets[10:12,9] = 1.43
    sim = NativeRollout(bundle,"cpu",model)
    out = np.concatenate([sim.step(row) for row in targets])
    expected = predict_full(bundle,"cpu",model,np.repeat(targets,SLOT,axis=0))
    np.testing.assert_allclose(out,expected,atol=.005,rtol=0)
    np.testing.assert_allclose(out.sum(1),expected.sum(1),atol=.02,rtol=0)
    sim.reset()
    np.testing.assert_array_equal(sim.step(targets[0]),out[:SLOT])
    with pytest.raises(ValueError):
        sim.step([np.nan]*24)

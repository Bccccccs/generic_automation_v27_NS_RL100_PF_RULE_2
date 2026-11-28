import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from flow_control.rom import taskb_deep24 as deep
from flow_control.rom.taskb_ssnn_data import sha256
from flow_control.taskc import long_bank as lb
from test_taskb_spatial_refine import small_model


def test_two_slot_increment_recovers_original_trajectory_and_keeps_release(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(303)
    anchor = small_model()
    head = deep.ResidualHead("attention64").eval()
    with torch.no_grad():
        head.readout[-1].bias.fill_(.13)
    anchor.save(tmp_path/"anchor.pt")
    (tmp_path/"fit_contract.json").write_text("{}")
    anchor_sha = sha256(tmp_path/"anchor.pt")
    deep.save_head(tmp_path/"attention64.pt",head,"attention64",anchor_sha)
    (tmp_path/"model_lock.json").write_text(json.dumps(dict(architecture=deep.FORMAT,
        anchor_sha256=anchor_sha,fit_contract_sha256=sha256(tmp_path/"fit_contract.json"),
        heads={"attention64":{"file_sha256":sha256(tmp_path/"attention64.pt")}})))
    actions = np.zeros((3,24))
    actions[1,1] = 1.43
    actions[2,[3,9]] = (.715,-.715)
    progress = []
    kernels,initial,audit = lb.build(tmp_path,actions,1,["cpu"],lambda i,n:progress.append((i,n)))
    assert progress[-1] == (9,9)
    assert audit["max_off_increment_N"] == 0
    for a,b in ((1,1),(2,1),(0,2)):
        u = lb._native_commands(actions[a],actions[b])
        waves = deep.predict_heads(anchor,{"attention64":head},u)
        waves["local"] = anchor.predict(u)[0]
        for m,w in waves.items():
            assert kernels[m].shape == (3,3,7,100,6)
            reconstructed = initial[m][a].copy()
            reconstructed[1:] += kernels[m][a,b,:-1]
            expected = lb._millisecond_bins(w[:7000])
            np.testing.assert_allclose(reconstructed,expected,atol=.002,rtol=1e-6)
            np.testing.assert_array_equal(kernels[m][:,0],0)

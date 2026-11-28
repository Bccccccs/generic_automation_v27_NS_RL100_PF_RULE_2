import json

import numpy as np
import pytest

torch = pytest.importorskip('torch')
from flow_control.rom import taskb_deep24 as deep
from flow_control.rom.taskb_ssnn_data import JETS, sha256
from flow_control.taskc import combo24_bank as bank
from flow_control.taskc.deep24_feedback import binned
from flow_control.taskc.v3_rms import catalog as old_catalog
from test_taskb_spatial_refine import small_model


def test_full_action_catalog_budget_groups_and_symmetry():
    u, labels, groups = bank.catalog()
    assert u.shape == (1201,24) and u.dtype == np.float64
    assert len(set(labels)) == len(set(map(tuple, u))) == 1201
    assert [groups.count(g) for g in ['off','single','same','mixed']] == [1,96,552,552]
    assert {tuple(-row) for row in u} == set(map(tuple, u))
    assert np.count_nonzero(u,axis=1).max() == 2
    assert np.abs(u).sum(axis=1).max() * .2 <= .286 + 1e-12


def test_selection_preserves_legacy_support_and_is_phase_sensitive():
    u, _, groups = bank.catalog()
    rng = np.random.default_rng(7)
    gains = rng.normal(0,.02,(100,1201))
    # These two actions trade places on half the backgrounds. Both have zero average
    # but give useful conditional decisions in the consensus of the two models.
    gains[:50,600:602] = (20.,-20.)
    gains[50:,600:602] = (-20.,20.)
    other = gains.copy()
    gains[:,1100] = 100.
    other[:,1100] = -100.
    selected = bank.select_slate(u,groups,gains,other)
    assert selected == bank.select_slate(u,groups,other,gains)
    assert len(set(selected)) == 48 and selected[0] == 0
    assert {600,601}.issubset(selected)
    assert np.any(u[selected] != 0, axis=0).all()
    assert set(np.asarray(groups)[selected]) == set(groups)
    np.testing.assert_array_equal(u[selected[:13]][:, np.asarray(JETS)-1], old_catalog()[0])
    with pytest.raises(ValueError):
        bank.select_slate(u,groups,gains,other,size=13)
    with pytest.raises(ValueError):
        bank.select_slate(u,groups,gains[:2],other)


def test_spawn_bank_keeps_requested_row_order_matches_original_models(tmp_path):
    torch.set_num_threads(1)
    anchor = small_model()
    head = deep.ResidualHead('attention64').eval()
    with torch.no_grad():
        head.readout[-1].bias.fill_(.25)
    anchor.save(tmp_path/'anchor.pt')
    (tmp_path/'fit_contract.json').write_text('{}')
    anchor_sha = sha256(tmp_path/'anchor.pt')
    deep.save_head(tmp_path/'attention64.pt',head,'attention64',anchor_sha)
    (tmp_path/'model_lock.json').write_text(json.dumps(dict(architecture=deep.FORMAT,
        anchor_sha256=anchor_sha, fit_contract_sha256=sha256(tmp_path/'fit_contract.json'),
        heads={'attention64':{'file_sha256':sha256(tmp_path/'attention64.pt')}})))
    u, _, _ = bank.catalog()
    pairs = [(101,231),(73,74),(0,0),(101,231)]
    calls = []
    total, first, audit = bank.build_bank(tmp_path,u,pairs,2,['cpu'],lambda n,m:calls.append((n,m)))
    assert calls[-1] == (4,4)
    assert audit['per_device']['cpu']['pairs'] == 4 and audit['native_checks']['cpu']
    for i, (a,b) in enumerate(pairs):
        cmd = bank._commands(u[a], u[b])
        reference = deep.predict_heads(anchor, {'attention64':head}, cmd)
        reference['local'] = anchor.predict(cmd)[0]
        for k, raw in reference.items():
            np.testing.assert_allclose(total[k][i],raw.sum(axis=1), atol=.002,rtol=0.)
            np.testing.assert_allclose(first[k][i],binned(raw[:bank.HISTORY]),atol=.002,rtol=0.)

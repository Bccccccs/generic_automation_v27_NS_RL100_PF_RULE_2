from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_taskb_spatial_refine import small_model
from flow_control.cli.taskb_deep24 import split
from flow_control.rom import taskb_deep24 as deep, taskb_spatial24 as spatial
from flow_control.rom.taskb_ssnn_data import JETS, sha256


def test_filtered_force_native_recurrence_across_chunks():
    rng = np.random.default_rng(19)
    values = rng.standard_normal((413, 6))
    for tau in (.005, .04):
        np.testing.assert_allclose(deep.filtered_force(values, tau), spatial.one_pole(values, tau), atol=1e-14)


@pytest.mark.parametrize("variant", (*deep.LEGACY_VARIANTS, *deep.GRID_VARIANTS))
def test_deep_causality_controls_and_serialized_head(tmp_path, variant):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    anchor = small_model()
    model = deep.DeepSpatialROM(anchor, variant)
    with torch.no_grad():
        model.head.readout[-1].weight.normal_(0., .02)
    model.head.eval()
    path = tmp_path/"anchor.pt"
    anchor.save(path)
    weights = tmp_path/"weights.pt"
    deep.save_head(weights, model.head, variant, sha256(path))
    restored = deep.load_head(weights, anchor, sha256(path))
    with pytest.raises(ValueError, match="合同"):
        deep.load_head(weights, anchor, "different")
    u = np.zeros((140, 24))
    u[11:39, 23] = -1.
    u[22:64, 2] = 2.
    u[51:78, 9] = 1.
    u[72:82, 23] = 1.
    wave = restored.predict(u)
    assert wave.shape == (140, 6)
    np.testing.assert_array_equal(model.predict(u), wave)
    np.testing.assert_array_equal(wave[:11], 0)
    np.testing.assert_allclose(wave, model.predict(np.maximum(u,0)) + model.predict(np.minimum(u,0)), atol=1e-8)
    for cut in (4, 20, 51, 75, 127):
        np.testing.assert_allclose(model.predict(u[:cut]), wave[:cut], rtol=2e-6, atol=5e-4)
    for jet in (2, 24):
        single = np.zeros((50, 24))
        single[:12, jet-1] = 1.
        correction = model.predict(single) - anchor.predict(single)[0]
        if jet == 2:
            np.testing.assert_array_equal(correction, 0)
        else:
            assert np.max(abs(correction)) > .01
    with pytest.raises(ValueError):
        model.predict(np.full((1, 24), np.nan))


def test_port_and_combination_holdout_include_every_occurence():
    def case(name, participants):
        u = np.zeros((15, 6))
        for i, j in enumerate(participants):
            u[i:i+2, JETS.index(j)] = 1.
        return SimpleNamespace(case_id=name, commands=u)
    cases = [case("a", [2]), case("b", [9]), case("ab", [2,9]), case("ba", [9,2]), case("bc", [9,17])]
    fit, held, donors = split(cases, [2])
    assert {c.case_id for c in fit} == {"b", "bc"} and {c.case_id for c in held} == {"a","ab","ba"}
    assert 2 not in donors
    fit, held, donors = split(cases, [2,9])
    assert {c.case_id for c in fit} == {"a", "b", "bc"} and {c.case_id for c in held} == {"ab","ba"}
    assert set(donors) == set(JETS)

def test_mirror_decoder_exchanges_left_and_right_outputs():
    torch.manual_seed(17)
    net = deep.make_head("mirror112_grid").eval()
    with torch.no_grad():
        net.readout[-1].weight.normal_(0., .05)
        zone = torch.randn(9, 6, deep.ZONE_FEATURES)
        force = torch.randn(9, 3, 6)
        gate = torch.rand(9, 1)
        left = net(zone, force.flatten(1), gate)
        swap = net.opposite
        right = net(zone[:, swap], force[:, :, swap].flatten(1), gate)
        torch.testing.assert_close(right, left[:, swap], atol=1.e-5, rtol=1.e-5)

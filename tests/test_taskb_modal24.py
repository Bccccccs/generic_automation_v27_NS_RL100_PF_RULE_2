import numpy as np

from flow_control.rom import taskb_modal24 as modal


def test_direct_modal_causality_geometry_and_cross_terms():
    rng = np.random.default_rng(11)
    commands = np.zeros((130, 24))
    geometry = rng.normal(size=(24, 10))
    zones = np.arange(24) % 6
    commands[3:25, 1] = -1
    commands[45:70, 6] = 1.43
    features = modal.encode(commands, geometry, zones)
    np.testing.assert_array_equal(features[:3], 0)
    np.testing.assert_array_equal(features[:45, :, modal.LINEAR_DIM:], 0)
    assert np.any(features[45:, :, modal.LINEAR_DIM:])
    for cut in (8, 50, 80):
        np.testing.assert_allclose(modal.encode(commands[:cut], geometry, zones), features[:cut], atol=2e-7)
    np.testing.assert_array_equal(features[:, :, :modal.LINEAR_DIM],
                                  modal.encode(commands, geometry, zones, interactions=False))
    weights = rng.normal(size=(features.shape[-1], 3))
    predicted = modal.decode(features, weights)
    mirror = modal.encode(commands, geometry, zones ^ 1)
    np.testing.assert_allclose(modal.decode(mirror, weights), predicted[:, modal.SWAP])

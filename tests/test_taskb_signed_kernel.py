import numpy as np
import pytest

pytest.importorskip("torch")
from flow_control.rom.taskb_signed_kernel import fit_library, interaction_features, predict_library
from flow_control.rom.taskb_ssnn_data import Case


def single(jet, sign, width):
    u = np.zeros((width + 6, 6))
    u[:width, jet] = sign
    response = np.zeros_like(u)
    response[:width] = sign * np.arange(1, width + 1)[:, None]
    response[width:] = sign * np.arange(6, 0, -1)[:, None]
    mask = np.ones(len(u), dtype=bool)
    if width == 6:
        mask[:4] = False
    return Case(str((jet, sign, width)), "train", "single", u, u, response, mask)


def test_single_library_matches_pulse_and_preserves_causal_prefix_at_unseen_edges():
    cases = [single(j, s, w) for j in range(6) for s in (-1, 1) for w in (4, 6)]
    lib = fit_library(cases)
    for c in cases:
        np.testing.assert_array_equal(predict_library(lib, c.commands), c.delta)
    u = np.zeros((30, 6))
    u[:12, 0] = 1.4
    u[3:8, 2] = -0.7
    u[12:17, 0] = -.5
    pred = predict_library(lib, u)
    for n in range(1, len(u)):
        np.testing.assert_allclose(predict_library(lib, u[:n]), pred[:n])
    np.testing.assert_array_equal(predict_library(lib, u * 0), u * 0)


def test_cross_port_interaction_needs_two_port_histories():
    control = np.zeros((100, 6))
    control[:20, 0] = 1.43
    np.testing.assert_array_equal(interaction_features(control), np.zeros((100, 72)))
    control[35:60, 3] = -1.43
    phi = interaction_features(control)
    assert not phi[:35].any() and phi[35:].any()
    np.testing.assert_array_equal(interaction_features(control[:15]), phi[:15])

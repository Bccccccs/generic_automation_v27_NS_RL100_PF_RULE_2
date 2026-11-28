import numpy as np
import pytest

pytest.importorskip("torch")

from flow_control.rom.taskb_pair_memory import encode, fit
from test_taskb_spatial_refine import small_model


@pytest.mark.parametrize("second", [5, 100])
def test_taper_and_features_are_causal_for_delayed_and_simultaneous_starts(second):
    anchor = small_model()
    u = np.zeros((230, 24))
    u[5:45, 1] = 1.43
    u[second:second+60, 8] = -1.43
    base, taper, x = encode(anchor, u)
    np.testing.assert_array_equal(taper[:second], base[:second])
    np.testing.assert_array_equal(x[:second], 0)
    for cut in (2, 20, 75, 125, 180):
        for partial, whole in zip(encode(anchor, u[:cut]), (base, taper, x)):
            np.testing.assert_allclose(partial, whole[:cut], atol=1e-5, rtol=1e-6)


def test_rms_regression_satisfies_joint_normal_equation():
    from flow_control.rom.taskb_pair_memory import WIDTH
    rng = np.random.default_rng(71)
    gram = np.eye(WIDTH)
    rhs = rng.normal(size=(WIDTH, 6))
    rate = rng.normal(size=WIDTH)
    rms_gram = np.outer(rate, rate)
    rms_rhs = rate * .3
    w = fit([(gram, rhs, rms_gram, rms_rhs)], 1)
    wave_grad = 1.001*w - rhs
    rms_grad = rms_gram @ w.sum(axis=1) - rms_rhs
    np.testing.assert_allclose(wave_grad + 6*rms_grad[:, None], 0, atol=1e-10)


def test_signed_lags_keep_the_average_over_the_previous_bin():
    from flow_control.rom.taskb_pair_contrast import flow_history
    q = np.zeros(305)
    q[5] = -1.43
    x = flow_history(q, signed=True)
    np.testing.assert_array_equal(x[:, 0], 0)
    np.testing.assert_allclose(x[5:8, 1:4], [[1,0,0], [0,0,.01], [0,0,.01]])
    np.testing.assert_allclose(x[105:108, 3:6], [[.01,0,0], [0,0,.01], [0,0,.01]])


def test_contrast_uses_only_first_pulse_library_and_preserves_every_prefix():
    from flow_control.rom.taskb_pair_contrast import predict, BINS
    anchor = small_model()
    u = np.zeros((250, 24))
    u[5:45, 1] = 1.43
    u[150:230, 8] = -1.43
    weights = np.random.default_rng(72).normal(size=(6, (BINS+1)*2, 6))
    wave = predict(anchor, u, weights, True)
    for cut in (3, 15, 145, 171, 243):
        np.testing.assert_allclose(predict(anchor, u[:cut], weights, True), wave[:cut], atol=1e-5)
    u[120, 3] = 1
    with pytest.raises(ValueError):
        predict(anchor, u, weights, True)

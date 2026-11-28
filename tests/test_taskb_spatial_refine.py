import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from flow_control.cli.taskb_spatial24 import load_model
from flow_control.rom import taskb_spatial24 as spatial
from flow_control.rom import taskb_spatial_refine as local
from flow_control.rom.taskb_ssnn_data import JETS, sha256


def small_model():
    zones = np.repeat(np.arange(6), 4)
    geometry = np.zeros((24, 10))
    geometry[:, 0] = zones // 2
    geometry[:, 1] = np.where(zones % 2, 1., -1.) * np.tile([.4, .2, .3, .5], 6)
    bank = {}
    for i, jet in enumerate(JETS):
        for sign in (-1, 1):
            levels = {}
            for q in (1., 2., 3.):
                size = (jet + q ** 2) * sign * np.arange(1., 7)
                on = np.linspace(.5, 1., 16)[:, None] * size[None, :]
                off = np.linspace(.8, .1, 20)[:, None] * size[None, :]
                levels[q] = (on, {k: off * k / 16 for k in (6, 16)})
            bank[i, sign] = levels
    model = local.LocalMemoryROM(geometry, zones, list(JETS), bank)
    with torch.no_grad():
        model.memory.readout[-1].bias.fill_(.6)
    return model


def test_shared_gain_is_bounded_and_mirror_uses_the_correct_output_pairs():
    model = small_model()
    model.geometry[4] = model.geometry[1]
    model.geometry[4, 1] *= -1
    donor, flip = local.neighboring_port(model.geometry, model.zones, 5, list(JETS))
    assert (donor, flip) == (2, True)
    model.neighbors[5] = (donor, flip)
    with torch.no_grad():
        model.gain.coefficients[-1].bias.fill_(15.)
    u = local.constant_pulse(40, 6, 1.)
    mirror = spatial.single_wave(model.bank, u, 2)[:, spatial.SWAP]
    np.testing.assert_allclose(model.neighbor_wave(5, 1., 40, 6, adjusted=True), mirror)
    for delta in (-1., 0., 1.):
        gain = model.gain(torch.zeros(3, 3), delta)
        assert bool(((gain >= .5) & (gain <= 2.)).all())


@pytest.mark.parametrize("sign", [-1, 1])
def test_own_knots_are_preserved_and_missing_flow_uses_companion_curvature(sign):
    model = small_model()
    model.flow_weights[sign] = .7
    del model.bank[JETS.index(2), sign][2.]
    def own(q):
        return spatial.single_wave(model.bank, local.constant_pulse(32, 6, sign * q), 2)
    def neighbor(q):
        return model.neighbor_wave(2, sign * q, 32, 6, adjusted=True)
    np.testing.assert_array_equal(model.pulse(2, sign, 32, 6, True), own(1.))
    expected = own(2.) + .7 * (neighbor(2.) - .5 * (neighbor(1.) + neighbor(3.)))
    np.testing.assert_allclose(model.pulse(2, sign * 2., 32, 6, True), expected)
    assert np.any(np.abs(expected - own(2.)) > 1e-4)


def test_24_signed_channels_mixed_gate_causality_and_public_reload(tmp_path):
    model = small_model()
    packet = tmp_path / "model.pt"
    model.save(packet)
    lock = dict(architecture=local.FORMAT, model_sha256=sha256(packet))
    (tmp_path / "model_lock.json").write_text(json.dumps(lock))
    loaded = load_model(tmp_path)
    for i in range(24):
        for sign in (-1., 1.):
            command = np.zeros((32, 24))
            command[:6, i] = sign
            wave = loaded.predict(command)[0]
            assert wave.shape == (32, 6) and np.all(sign * wave[4] > 0)
    u = np.zeros((65, 24))
    u[:12, 3], u[:12, 9] = 1., -1.
    pred, base = model.predict(u)
    np.testing.assert_array_equal(pred, base)
    u[22:40, 12] = 2.
    u[33:47, 0] = .7
    full, additive = model.predict(u)
    assert np.max(abs(full-additive)) > .01
    np.testing.assert_array_equal(full, loaded.predict(u)[0])
    for cut in (2, 12, 21, 28, 42, 51):
        np.testing.assert_allclose(full[:cut], loaded.predict(u[:cut])[0], atol=1e-5, rtol=1e-6)
    np.testing.assert_array_equal(loaded.predict(np.zeros((16, 24)))[0], np.zeros((16, 6)))
    for invalid in (np.empty((0, 24)), np.zeros((2, 23)), np.full((1, 24), np.nan)):
        with pytest.raises(ValueError):
            loaded.predict(invalid)


def test_training_trajectory_loss_masks_padding_and_backpropagates():
    b, n = 2, 4
    truth = torch.arange(b*n*6).reshape(b, n, 6).float()/5
    w = torch.tensor([[.5, .5, 0., 0.], [.25, .25, .25, .25]])
    tail = torch.tensor([[0., 1., 0., 0.], [0., 0., .5, .5]])
    prediction = (truth + .2).detach().requires_grad_()
    loss = local.trajectory_loss(prediction, truth, torch.ones_like(truth), w, tail)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(prediction.grad).all()
    assert torch.count_nonzero(prediction.grad[0, 2:]) == 0
    assert torch.count_nonzero(prediction.grad[:,:2]) > 0

"""Residual covariance, sampling support, common noise and score masks."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from flow_control.rom import taskb_v3_residual as rom


def test_native_variance_matches_direct_recursion():
    torch.set_num_threads(1)
    torch.manual_seed(17)
    head = rom.ResidualHead("colored_adaptive")
    commands = np.zeros((401, 6))
    commands[41:150, 0] = 1.43
    commands[113:210, 2] = -0.715
    x, gate = (torch.from_numpy(a)[None] for a in rom.features(commands))
    q, _ = head.innovation(x, gate)
    latent, local, rho, _, load = head.moments(x, gate)
    expected = []
    var = torch.zeros_like(rho)
    for row in q[0]:
        var = rho.square() * var + (1 - rho.square()) * row
        expected.append(var)
    torch.testing.assert_close(latent[0], torch.stack(expected), atol=2e-6, rtol=1e-5)
    assert torch.count_nonzero(latent[0, :41]) == 0
    assert torch.all(latent[0, 210:] > 0)
    assert torch.all(rho < 1)
    assert torch.any(torch.abs(rom.covariance(latent, local, load)[0, 200].triu(1)) > 0)


def test_sampling_is_causal_reproducible_and_all_off_is_zero():
    torch.set_num_threads(1)
    torch.manual_seed(17)
    head = rom.ResidualHead("colored_adaptive")
    q = np.zeros((300, 6))
    q[40:85, 0] = 1.43
    q[180:190, 3] = -1.43
    full = rom.draw(head, None, *rom.features(q), seed=61118, particles=16)
    truncated = rom.draw(head, None, *rom.features(q[:160]), seed=61118, particles=16)
    np.testing.assert_array_equal(full[:, :160], truncated)
    np.testing.assert_array_equal(full[:, :40], 0)
    assert np.any(np.std(full[:, 100:160], axis=0) > 0)
    for model, sigma in ((head, None), (None, np.ones(6))):
        sample = rom.draw(model, sigma, *rom.features(np.zeros((251, 6))), seed=61118, particles=16)
        np.testing.assert_array_equal(sample, 0)


def test_scoring_masks_both_increment_ends_and_learns():
    torch.set_num_threads(1)
    torch.manual_seed(29)
    head = rom.ResidualHead("colored_adaptive")
    q = np.zeros((680, 6))
    q[:160, 0] = 1.43
    x, gate = [torch.from_numpy(a)[None] for a in rom.features(q)]
    label = torch.randn(1, len(q), 6)
    mask = torch.ones(1, len(q), dtype=torch.bool)
    mask[:, :72] = False
    moments = head.moments(x, gate)
    original, *_ = rom.objective(moments, label, mask, gate)
    label[:, :72] = 1e6
    changed, *_ = rom.objective(moments, label, mask, gate)
    torch.testing.assert_close(original, changed)
    changed.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())

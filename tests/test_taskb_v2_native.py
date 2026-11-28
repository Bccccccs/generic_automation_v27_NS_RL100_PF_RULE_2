"""Causal forecasts, stable poles and matched B56 loss exposure on native rows."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from flow_control.cli.taskb_b56_horizon import HORIZONS, batch_loss
from flow_control.rom import taskb_b56 as b56
from flow_control.rom.probabilistic_rom import ProbabilisticEnsembleROM
from flow_control.rom.taskb_ssnn_damped import CommandSegments, DampedMemorySSNN, FREQ_HIGH, FREQ_LOW
from flow_control.rom.taskb_ssnn_memory import response_states


def test_damped_features_match_original_and_are_causal():
    torch.set_num_threads(1)
    model = DampedMemorySSNN(8, 0.1, 12)
    rng = np.random.default_rng(17)
    u = np.zeros((180, 6), dtype=np.float32)
    u[0:23, 1] = 1.43
    u[29:95, 2:4] = -0.715
    u[120:150] = rng.uniform(-1, 1, (30, 6))
    torch.testing.assert_close(model.features(CommandSegments.from_commands(u)),
                               torch.from_numpy(response_states(u, model.dt)), rtol=1e-3, atol=3e-6)
    with torch.no_grad():
        model.readout.weight.normal_()
        model.tau_adjustment.uniform_(-1, 1)
        model.frequency_adjustment.uniform_(-1, 1)
        full, _ = model.rollout(torch.from_numpy(u[None]))
        short, _ = model.rollout(torch.from_numpy(u[None, :110]))
        off, _ = model.rollout(torch.zeros(1, 180, 6))
        torch.testing.assert_close(full[:, :110], short)
        assert torch.count_nonzero(off) == 0
        tau, freq = model.pole_values()
        assert torch.all(tau > 0) and torch.all(freq >= FREQ_LOW) and torch.all(freq <= FREQ_HIGH)
        assert torch.all((model.rates() * model.dt).exp().abs() < 1)
    model.features(CommandSegments.from_commands(u), np.arange(0, len(u), 3)).square().mean().backward()
    assert torch.count_nonzero(model.tau_adjustment.grad) == len(model.tau_adjustment)
    assert torch.count_nonzero(model.frequency_adjustment.grad) == len(model.frequency_adjustment)


@pytest.mark.parametrize("horizon", HORIZONS)
def test_b56_subwindows_use_same_scored_rows(horizon):
    torch.set_num_threads(1)
    model = ProbabilisticEnsembleROM(input_lags=200, output_lags=10, hidden_sizes=(8, 8, 8), member_seeds=(42,))
    stream = b56.tracks(model, [np.zeros((500, 6)), np.zeros((500, 6))])
    stream.mask[:] = True
    stream.mask[0, :37] = False
    context = b56.padded_context(model, torch.zeros_like(stream.target))
    blocks = np.array([[0, 0], [1, 0]])
    member = model.members[0]
    loss, count = batch_loss(model, member, stream, context, blocks, horizon)
    stream.target[0, :37] = 1.0e7
    changed, same = batch_loss(model, member, stream, context, blocks, horizon)
    assert count == same == 963
    torch.testing.assert_close(loss, changed)
    changed.backward()
    assert all(torch.isfinite(p.grad).all() for p in member.parameters())

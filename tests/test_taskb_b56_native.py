"""Check that sparse-history B56 remains causal and matches the original heads."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from flow_control.rom import taskb_b56 as native
from flow_control.rom.probabilistic_rom import ProbabilisticEnsembleROM


def test_native_mean_feedback_matches_reference_forward():
    torch.set_num_threads(1)
    rng = np.random.default_rng(17)
    scaler = {f"{prefix}_{key}": value for prefix in ("input", "output")
              for key, value in (("mean", [0.3] * 6), ("scale", [1.6] * 6))}
    model = ProbabilisticEnsembleROM(input_lags=len(native.INPUT_DELAYS), output_lags=len(native.OUTPUT_DELAYS),
                                    hidden_sizes=(12, 12, 12), member_seeds=(42, 43), dt_s=native.DT,
                                    scaler=scaler)
    flow = rng.normal(size=(140, 6))
    tracks = native.tracks(model, [flow, -flow[:102]])
    rolled = native.rollout(model, tracks, keep_spread=True)
    expected = [[], [], []]
    u0, y0 = (torch.as_tensor(x[0], dtype=torch.float32) for x in model.scaled(native.ZERO, native.ZERO))
    u = torch.as_tensor(model.scaled(flow, native.ZERO)[0], dtype=torch.float32)
    past = []
    with torch.no_grad():
        for k in range(len(flow)):
            ut = [u[k - lag] if k >= lag else u0 for lag in native.INPUT_DELAYS]
            yt = [past[k - lag] if k >= lag else y0 for lag in native.OUTPUT_DELAYS]
            x = torch.cat(ut + yt)
            mu, logvar = (torch.stack(items) for items in zip(
                *(model.forward(member, x) for member in model.members), strict=True))
            average = mu.mean(0)
            past.append(average)
            for store, value in zip(expected, (average, mu, logvar.exp()), strict=True):
                store.append(value)
    torch.testing.assert_close(rolled[0][0], torch.stack(expected[0]), atol=3e-7, rtol=1e-6)
    torch.testing.assert_close(rolled[1][:, 0], torch.stack(expected[1], dim=1), atol=3e-7, rtol=1e-6)
    torch.testing.assert_close(rolled[2][:, 0], torch.stack(expected[2], dim=1), atol=3e-7, rtol=1e-6)
    short = native.rollout(model, native.tracks(model, [flow[:70]]), keep_spread=True)
    torch.testing.assert_close(short[0][0], rolled[0][0, :70])
    physical = native.physical_distribution(model, rolled)
    np.testing.assert_allclose(physical["total_var"], physical["aleatoric_var"] + physical["epistemic_var"])

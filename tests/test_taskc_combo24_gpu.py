import numpy as np
import pytest

torch = pytest.importorskip("torch")
cp = pytest.importorskip("cupy")
from flow_control.rom import taskb_deep24 as deep
from flow_control.taskc.combo24_gpu import ComboHead, gains_N


@pytest.fixture(params=[0, 1], ids=["gpu0", "gpu1"])
def device(request):
    try:
        count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        if exc.status not in (35, 100):  # insufficient driver or no visible device
            raise
        pytest.skip(str(exc))
    if request.param >= count:
        pytest.skip("该设备序号不可见")
    return request.param


@pytest.mark.parametrize("variant", ["attention64", "mlp64"])
def test_frozen_head_matches_cpu_sparse_and_chunked(device, variant):
    rng = np.random.default_rng(197)
    torch.manual_seed(9)
    torch.set_num_threads(1)
    head = deep.ResidualHead(variant).eval()
    with torch.no_grad():
        head.readout[-1].weight.normal_(std=.035)
    n = 3089
    context = deep.Context(rng.normal(size=(n, 6, deep.ZONE_FEATURES)).astype("f"),
                           rng.normal(size=(n, 18)).astype("f"),
                           rng.uniform(size=(n, 1)).astype("f"),
                           rng.normal(scale=500, size=(n, 6)))
    context.gate[::7] = 0
    expected = deep.evaluate_head(head, context.zone, context.force, context.gate, context.base)
    gpu = ComboHead(head, device)
    pred = gpu.predict_context(context)
    np.testing.assert_array_equal(pred[::7], context.base[::7])
    assert np.max(np.abs(expected - context.base)) > 100
    np.testing.assert_allclose(pred, expected, rtol=0, atol=.002)
    context.gate.fill(0)
    np.testing.assert_array_equal(gpu.predict_context(context), context.base)


def test_batch_gains_match_native_direct_totals_including_cancellation(device):
    rng = np.random.default_rng(19)
    off = 18000. + rng.normal(scale=4000, size=(4, 5000))
    off[-1] = 100.
    delta = rng.normal(scale=230, size=(515, 5000))
    delta[0].fill(0.)
    delta[1] = -off[0]
    delta[2] = -off[1] + rng.normal(scale=.00002, size=5000)
    delta[-1].fill(15.)
    predicted = gains_N(off, delta, device)
    expected = np.stack([o.std()-(o+delta).std(axis=1) for o in off])
    assert predicted.dtype == np.float64
    np.testing.assert_allclose(predicted, expected, rtol=0., atol=2e-10)

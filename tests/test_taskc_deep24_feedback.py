import numpy as np
import pytest

torch = pytest.importorskip("torch")
from flow_control.taskc import deep24_feedback as rl


@pytest.mark.parametrize("n", [101, 128])
def test_random_background_preserves_joint_spectrum_and_mean(n):
    rng = np.random.default_rng(500)
    x = rng.normal(size=(n,6)) + np.arange(6)
    ft = np.fft.rfft(x, axis=0)
    y = rl.random_phases(ft, n, rng)
    fy = np.fft.rfft(y, axis=0)
    np.testing.assert_allclose(fy[:, :, None] * fy[:, None, :].conj(),
                               ft[:, :, None] * ft[:, None, :].conj(), atol=1e-10)
    np.testing.assert_allclose(y.mean(0), x.mean(0), atol=1e-12)
    assert not np.allclose(y, x)


def test_rewards_use_native_recovery_and_sum_before_demeaning():
    rng = np.random.default_rng(41)
    off = rng.normal(size=(3,rl.STEPS,6))
    delta = rng.normal(size=(4,rl.STEPS,6))
    delta[:, :2000] = 0  # Entire reward must come from the off-command recovery here.
    result = rl.gains(off.sum(-1), delta.sum(-1))
    for j, wave in enumerate(off):
        for i, change in enumerate(delta):
            actual = 100*(1-(wave+change).sum(-1).std()/wave.sum(-1).std())
            assert result[j,i] == pytest.approx(actual, abs=1e-10)
    with pytest.raises(ValueError):
        rl.gains(np.ones((1, rl.STEPS)), delta.sum(-1))


def test_causal_history_and_startup_only_ablation():
    torch.manual_seed(7)
    rng = np.random.default_rng(88)
    wave = rng.normal(size=(rl.HISTORY+rl.STEPS,6))
    changed = wave.copy()
    changed[2*rl.HISTORY:] += 1e5
    bg = rl.Backgrounds.from_windows([wave, changed])
    np.testing.assert_array_equal(bg.before[0], bg.before[1])
    np.testing.assert_array_equal(bg.during[0], bg.during[1])
    net = rl.Policy(np.zeros(6), np.ones(6))
    before = rl.tensor(bg.before)
    during = rl.tensor(bg.during)
    # Warm start distributions are exactly uniform, independent of measured state.
    np.testing.assert_allclose(net.logits(before).softmax(-1).detach(), 1/rl.N_ACTIONS, atol=1e-7)
    np.testing.assert_allclose(net.logits(before, during, torch.zeros(2, dtype=torch.long))
                               .softmax(-1).detach(), 1/rl.N_ACTIONS, atol=1e-7)
    for branch in (net.first, net.second):
        torch.nn.init.normal_(branch[-1].weight)
    delta = torch.randn(rl.N_ACTIONS, during.shape[-1])
    first, _, _ = rl.act(net, before, during, delta, sample=False)
    changed, _, _ = rl.act(net, before, -during*1000, -delta, sample=False)
    np.testing.assert_array_equal(first//rl.N_ACTIONS, changed//rl.N_ACTIONS)
    for new in (during, -during*1000):
        ids, prob, _ = rl.act(net, before, new, delta, sample=False, feedback=False)
        expected, expected_prob, _ = rl.act(net, before, during, delta*0, sample=False, feedback=False)
        torch.testing.assert_close(ids, expected)
        torch.testing.assert_close(prob, expected_prob)


def test_action_domain_and_historical_comparator():
    actions, labels = rl.catalog()
    assert [labels[i] for i in rl.LEGACY] == ["J19_+1.43","J02_+1.43","J11_-1.43","J02_+1.43"]
    assert rl.N_PAIRS == 169
    for a in range(rl.N_ACTIONS):
        for b in range(rl.N_ACTIONS):
            wave = rl.command_path((a,a,b,b), actions)
            np.testing.assert_array_equal(wave[2000:], 0)
            assert np.abs(wave).sum() * .0001 <= .286 + 1e-12

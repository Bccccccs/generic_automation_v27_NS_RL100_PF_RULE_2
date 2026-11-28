"""Long stationary surrogate force backgrounds from a six-channel empirical spectrum."""
import numpy as np


def _training_bins(trace, dt):
    raw = np.asarray(trace, dtype=np.float64)
    if not np.isfinite(dt) or dt<=0:
        raise ValueError("背景分箱步长须为有限正数")
    stride = round(dt / .0001)
    if (raw.ndim != 2 or raw.shape[1] != 6 or stride < 1 or len(raw) < 2 * stride
            or len(raw) % stride or not np.isclose(dt, stride * .0001, rtol=0, atol=1e-12)
            or not np.isfinite(raw).all()):
        raise ValueError("需要六区有限原生数据和可整除的分箱步长")
    return raw.reshape(-1, stride, 6).mean(1)


def backgrounds(trace, seed, count, slots, *, dt=.001):
    """Generate independent Gaussian records with the biased empirical cross-covariance.

    Using the centered trace/sqrt(n) as a multichannel moving-average filter gives
    S_ij(f) = X_i(f) conj(X_j(f))/n. Retaining only valid convolution samples avoids
    periodic wraparound, startup transients, and any splice at the source trace length.
    """
    reference = _training_bins(trace, dt)
    bins_per_slot = round(.1 / dt)
    if (not isinstance(count, (int, np.integer)) or count < 1 or not isinstance(slots, (int, np.integer))
            or slots < 1 or not np.isclose(bins_per_slot * dt, .1, rtol=0, atol=1e-12)):
        raise ValueError("样本数量、决策槽数须为正，分箱须整除100ms")
    count, slots = int(count), int(slots)
    size = bins_per_slot * (slots + 4)
    n = len(reference)
    mean = reference.mean(axis=0)
    taps = (reference - mean) / np.sqrt(n)
    innovation_count = size + n - 1
    nfft = 1 << (innovation_count - 1).bit_length()
    transfer = np.fft.rfft(taps, n=nfft, axis=0)
    rng = np.random.default_rng(seed)
    result = np.empty((count, size, 6), dtype=np.float32)
    batch = max(1, min(32, 800000 // nfft))
    for i in range(0, count, batch):
        rows = min(batch, count - i)
        white = rng.standard_normal((rows, innovation_count))
        innovations = np.fft.rfft(white, n=nfft, axis=1)
        # At n-1 <= t < innovation_count all n input taps refer to real white draws.
        colored = np.fft.irfft(innovations[:, :, None] * transfer, n=nfft, axis=1)
        result[i:i+rows] = colored[:, n-1:innovation_count] + mean
    return result


def _diagnostics(waves, mean, dt):
    n, t, _ = waves.shape
    # Keep the physical training mean when comparing records, including their DC variation.
    lags = [round(k / dt) for k in (0., .01, .05, .1, .3) if round(k / dt) < t]
    covariance = np.zeros((len(lags), 6, 6))
    total = np.zeros(6)
    length = min(t, round(.5 / dt))
    step = max(1, length // 2)
    window = np.hanning(length)
    power = np.zeros(length // 2 + 1)
    segments = range(0, t-length+1, step)
    for wave in waves:
        x = np.asarray(wave, dtype=float) - mean
        total += x.sum(0)
        for j, k in enumerate(lags):
            covariance[j] += x[k:].T @ x[:t-k]
        summed = x.sum(1)
        for start in segments:
            f = np.fft.rfft(summed[start:start+length] * window)
            power += abs(f)**2
    for j, k in enumerate(lags):
        covariance[j] /= n * (t-k)
    scale = np.sqrt(covariance[0].diagonal())
    correlation = covariance / np.maximum(scale[:,None]*scale[None,:], 1e-30)
    frequencies = np.fft.rfftfreq(length, dt)
    if length % 2 == 0:
        power[1:-1] *= 2
    else:
        power[1:] *= 2
    power /= max(power.sum(), 1e-30)
    bands = [(0.,4.),(4.,12.),(12.,40.),(40.,120.),(120.,float("inf"))]
    return dict(count=n, samples=t, mean_N=(mean + total/(n*t)).tolist(), rms_about_fit_mean_N=scale.tolist(),
                cross_correlation_lags_s=[k*dt for k in lags], cross_correlation=correlation.tolist(),
                sum_force_welch_power_fractions=[float(power[(frequencies>=lo)&(frequencies<hi)].sum())
                                                 for lo,hi in bands])


def background_audit(trace, waves, *, dt=.001):
    reference = _training_bins(trace, dt)
    values = np.asarray(waves)
    if (values.ndim != 3 or values.shape[0] < 1 or values.shape[1] < 3 or values.shape[2] != 6
            or not np.isfinite(values).all()):
        raise ValueError("待审计的背景应为有限六区力轨迹")
    return dict(method="six empirical FIR taps per lag, single independent white innovation stream per episode, valid convolution",
                native_dt_s=.0001, bin_dt_s=dt, taps=len(reference), psd_bands_Hz=["0-4","4-12","12-40","40-120","120+"],
                training=_diagnostics(reference[None], reference.mean(0), dt),
                generated=_diagnostics(values, reference.mean(0), dt))

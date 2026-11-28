import numpy as np
import pytest

from flow_control.taskc.long_background import backgrounds, background_audit


def test_long_valid_convolution_and_bin_means():
    rng = np.random.default_rng(491)
    reference = rng.normal(size=(91,6))+np.arange(6)
    raw = np.repeat(reference,10,axis=0)
    raw[::10] -= 7
    raw[1::10] += 7
    values = backgrounds(raw,211,3,20)
    assert values.shape == (3,2400,6) and values.dtype == np.float32
    white = np.random.default_rng(211).normal(size=(3,2400+90))
    for i in range(3):
        for z in range(6):
            h = reference[:,z]-reference[:,z].mean()
            expected = np.convolve(white[i],h/np.sqrt(len(h)),mode="valid")+reference[:,z].mean()
            np.testing.assert_allclose(expected,values[i,:,z],atol=1e-6,rtol=1e-6)
    np.testing.assert_array_equal(values,backgrounds(raw,211,3,20))
    assert not np.array_equal(values[:,91:],values[:,:-91])


def test_cross_spectrum_and_scale_for_independent_long_records():
    rng = np.random.default_rng(151)
    latent = rng.normal(size=(800,2))
    latent = np.stack([np.convolve(x,np.ones(22)/np.sqrt(22),mode="same") for x in latent.T],axis=1)
    train = (latent @ rng.normal(size=(2,6)))+np.arange(6)
    raw = np.repeat(train,10,axis=0)
    wave = backgrounds(raw,337,64,50)
    assert wave.shape == (64,5400,6)
    audit = background_audit(raw,wave)
    for key,tolerance in (("rms_about_fit_mean_N",.08),("sum_force_welch_power_fractions",.15)):
        np.testing.assert_allclose(audit["training"][key],audit["generated"][key],atol=tolerance,rtol=.05)
    np.testing.assert_allclose(audit["training"]["cross_correlation"][0],
                               audit["generated"]["cross_correlation"][0],atol=.035)
    assert backgrounds(raw,855,1,100).shape == (1,10400,6)
    with pytest.raises(ValueError):
        backgrounds(raw[:19],321,1,1)

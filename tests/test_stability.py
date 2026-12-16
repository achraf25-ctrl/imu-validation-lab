import numpy as np
import pytest
from imulab.stability import allan, rest_bias


def test_allan_constant_and_linear_rate():
    x = np.ones((128,3))
    assert not allan(x, 10)[:,1:].any()
    slope = np.arange(len(x))[:,None]*x
    result = allan(slope, 1)
    np.testing.assert_allclose(result[:,1], result[:,0]/np.sqrt(2))


def test_bias_rejects_single_block_impulse():
    x = np.full((300,3), .5)
    x[60:120] += 9
    np.testing.assert_allclose(rest_bias(x), .5)
    x[1,2] = np.nan
    with pytest.raises(ValueError):
        rest_bias(x)
    with pytest.raises(ValueError):
        allan(x, 10)


def test_white_rate_noise_slope():
    curve = allan(np.random.default_rng(18).normal(size=(16000,3)), 100)
    np.testing.assert_allclose(curve[:5,1], 1/np.sqrt(100*curve[:5,0]), rtol=.1)

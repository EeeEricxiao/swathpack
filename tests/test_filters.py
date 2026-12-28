import numpy as np
import pytest

from research.filters import constrained, fit, linear, quantize
from research.layout import ONE, TAPS, available, encode_bank


def test_affine_law_and_unseen_support():
    rng = np.random.default_rng(92)
    a = np.zeros(1000, TAPS)
    a["band"] = 12
    a["code"] = 63
    a["neighbors"] = rng.integers(0, 65536, (len(a), 10))
    x = a["neighbors"].astype(np.int32)
    a["value"] = (3 * x[:, 5] + x[:, 6] + 2) // 4
    a["code"][0] = 1
    a["neighbors"][0, ~available(1)] = 0
    a["value"][0] = a["neighbors"][0, 6]
    bank, report = fit(a)
    assert report["63"]["selected"]["absolute_eighths"] < len(a) * 3
    assert report["63"]["selected"]["nearest_exact"] > 500
    assert not report["1"]["fitted"]
    np.testing.assert_array_equal(bank[:63], linear()[:63])
    assert abs(int(bank[63, 5]) - ONE * 0.75) <= 2
    assert abs(int(bank[63, 6]) - ONE * 0.25) <= 2
    assert len(encode_bank(bank)) == 1280


def test_outliers_and_constant_inputs():
    a = np.zeros(128, TAPS)
    a["code"] = 63
    a["band"] = 4
    a["value"] = 65535
    a["neighbors"] = 65535
    bank, _ = fit(a)
    assert bank[63].sum() == ONE
    x = np.array([1.0, 1.01, 1.02])
    v = constrained(np.outer(x, x))
    assert abs(v.sum() - 1) < 1.0e-7 and np.max(np.abs(v)) < 2
    assert quantize(v).sum() == ONE
    for v in [np.array([3.0, -2.0]), np.array([0.5, 0.4])]:
        with pytest.raises(ArithmeticError):
            quantize(v)


def test_bad_support():
    a = np.zeros(512, TAPS)
    with pytest.raises(ValueError, match="invalid code"):
        fit(a)
    a["code"] = 8
    with pytest.raises(ValueError, match="band"):
        fit(a)
    a["band"] = 5
    a["neighbors"][0, 0] = 1
    with pytest.raises(ValueError, match="support"):
        fit(a)

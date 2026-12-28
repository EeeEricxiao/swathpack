import numpy as np
import pytest

from research import audit_split, geography
from tests.test_layout import sample


def test_direct_inverse_and_geocentric_coordinates():
    data, _ = sample()
    chip = geography.inspect("chip", data)
    projected = audit_split.center(data[: chip.prefix])
    assert projected == (32631, 500000, 0)
    point = audit_split.geodetic([projected])
    np.testing.assert_allclose(point, [[chip.lon, chip.lat]], rtol=0, atol=1e-12)
    ll = np.array([[3.0, 0.0], [-25.0, 55.0], [31.0, 41.0], [1.0, 67.0]])
    native = geography.coordinates([geography.Chip("a", "a", "a", 128, *loc) for loc in ll])
    manual = audit_split.cartesian(ll)
    np.testing.assert_allclose(native, manual, rtol=0, atol=1e-7)


def test_all_pairs():
    x = np.random.default_rng(885).normal(size=(854, 3))
    sel = x[:, 2] > 0
    np.testing.assert_allclose(audit_split.brute(x, sel), geography.nearest(x, x[sel]))
    with pytest.raises(ValueError, match="empty"):
        audit_split.brute(x, np.zeros(len(x), bool))

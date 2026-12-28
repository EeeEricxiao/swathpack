import itertools

import numpy as np
import pytest

from research import ans, tables


def test_vectorized_events_against_scalar_specification():
    rng = np.random.default_rng(555)
    for group in range(4):
        mu = np.tile(np.arange(16), 100) + 3200
        mean = np.r_[mu, 0, 8 * 65535, -8, 900000]
        logits = np.r_[np.repeat(np.arange(-23, 77), 16), 0, 0, 1, -30]
        y = rng.integers(0, 65536, len(mean))
        y[::3] = rng.integers(360, 440, len(y[::3]))
        stream = tables.events(group, np.column_stack((mean, logits)), y)
        expected = [
            ans.event(ans.context(group, int(m), int(s)), int(v))
            for m, s, v in zip(mean, logits, y, strict=True)
        ]
        np.testing.assert_array_equal(np.column_stack(stream), expected)
        h = np.zeros((ans.ROWS, ans.SYMBOLS), np.int64)
        tables.accumulate(h, stream)
        assert h.sum() == len(y)


def test_integer_allocation_agrees_with_exhaustive_search():
    rng = np.random.default_rng(414)
    for n in (2, 3, 4):
        for total in range(n, 13):
            counts = np.asarray(
                [c for c in itertools.product(range(1, total + 1), repeat=n) if sum(c) == total]
            )
            for p in [rng.random(n), np.ones(n), np.arange(n), rng.random(n) ** 8]:
                f = tables.frequencies(p, total)
                assert f.sum() == total and f.min() >= 1
                optimum = (np.log(counts) @ p).max()
                assert abs(np.log(f.astype(float)) @ p - optimum) < 1e-10


def test_probability_floor_even_with_no_examples():
    prior = tables.prior()
    assert prior.shape == (ans.ROWS, ans.SYMBOLS)
    np.testing.assert_allclose(prior.sum(axis=1), 1, rtol=0, atol=1e-14)
    h = np.zeros(prior.shape, np.int64)
    h[-1, 0] = 5000000
    f = tables.calibrate(h)
    assert np.all(f.sum(axis=1) == ans.TOTAL)
    assert f.min() >= 1 and f[-1, 0] > 32000
    stream = tables.events(3, np.array([[0, 0], [100, 4], [8 * 50000, 60]]), np.array([0, 20, 0]))
    assert np.all(tables.ideal_bits(f, stream) > 0)


@pytest.mark.parametrize("p", [[0, 0], [1, -1], [np.nan, 1], [], [np.inf]])
def test_bad_pmf(p):
    with pytest.raises(ValueError):
        tables.frequencies(p)

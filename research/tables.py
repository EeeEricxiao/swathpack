"""Vectorized entropy events and Q15 table estimation from the training split."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.special import expit

from .ans import ESCAPE, ROWS, SYMBOLS, TOTAL, R

LEVELS = 28
FRACTIONS = 5
BLOCK = LEVELS * FRACTIONS


class Events(NamedTuple):
    row: np.ndarray
    symbol: np.ndarray
    k: np.ndarray
    literal: np.ndarray


def events(group, output, values):
    """Match the signed partition of the scalar specification in ans.py."""
    if not 0 <= group < 4 or output.shape != (len(values), 2):
        raise ValueError("wrong entropy group or prediction shape")
    mean, level = output.astype(np.int32, copy=False).T
    y = values.astype(np.int32, copy=False)
    if np.any((y < 0) | (y > 65535)):
        raise ValueError("sample outside uint16")
    level = level.clip(-16, 63)
    mean = mean.clip(0, 65535 * 8)
    center = (mean + 4) >> 3
    bits = np.maximum(0, (level - 8) >> 2)
    width = 1 << bits
    fraction = (mean - center * 8 + (bits > 0) * np.int32(4) + (width >> 1)) >> bits
    row = (group * LEVELS + level - 4 * bits + 16) * FRACTIONS + np.abs(fraction)
    shifted = y - center + (width >> 1)
    q = shifted >> bits
    sign = np.where(fraction < 0, -1, 1).astype(np.int32)
    escaped = np.abs(q) > R
    symbol = np.where(escaped, ESCAPE, R + q * sign)
    low = np.where(escaped, y, shifted & (width - 1))
    return Events(row, symbol, np.where(escaped, 16, bits), low)


def accumulate(hist, stream: Events):
    z = stream.row * SYMBOLS + stream.symbol
    hist += np.bincount(z, minlength=ROWS * SYMBOLS).reshape(ROWS, SYMBOLS)


def ideal_bits(counts, stream: Events):
    """Bits under the serialized probabilities, before framing and rANS termination."""
    mass = counts[stream.row, stream.symbol].astype(np.float64)
    return 15 - np.log2(mass) + stream.k


def prior():
    """Discretized logistic law with the requested standard deviation."""
    row = np.arange(ROWS)[:, None] % BLOCK
    sd = np.exp2((row // FRACTIONS - 16) / 4)
    location = (row % FRACTIONS) / 8
    scale = sd * np.sqrt(3) / np.pi
    x = np.arange(-R, R + 1) - location
    # sigma(a) - sigma(b) without catastrophic cancellation in the right tail.
    p = expit((x + 0.5) / scale) * expit((0.5 - x) / scale) * (-np.expm1(-1 / scale))
    overflow = expit((-R - 0.5 - location) / scale) + expit((location - R - 0.5) / scale)
    return np.column_stack((p, overflow))


def frequencies(mass, total=TOTAL):
    """Minimize expected code length with strictly positive integer counts.

    Start near the unconstrained optimum. One more slot at count n saves
    p log(1+1/n) nats. These gains decrease, so exchanging the cheapest
    removable slot for the best addition until no move helps is globally
    optimal. Stable argmax gives the lower symbol priority on equal gains.
    """
    p = np.asarray(mass, dtype=np.float64)
    if (
        p.ndim != 1
        or not 1 <= len(p) <= total <= 65535
        or not np.isfinite(p).all()
        or not np.isfinite(p.sum())
        or p.sum() <= 0
        or p.min() < 0
    ):
        raise ValueError("invalid categorical mass vector")
    p = p / p.sum()
    counts = 1 + np.floor((total - len(p)) * p).astype(np.int64)
    while counts.sum() < total:
        counts[np.argmax(p * np.log1p(1.0 / counts))] += 1
    while np.any(counts > 1):
        cost = np.where(counts == 1, np.inf, p * np.log1p(1 / np.maximum(counts - 1, 1)))
        gain = p * np.log1p(1.0 / counts)
        lose = int(np.argmin(cost))
        win = int(np.argmax(gain))
        if cost[lose] >= gain[win] or lose == win:
            break
        counts[lose] -= 1
        counts[win] += 1
    return counts.astype("<u2")


def calibrate(hist, strength=96.0):
    if (
        hist.shape != (ROWS, SYMBOLS)
        or hist.dtype.kind not in "iu"
        or hist.min() < 0
        or not np.isfinite(strength)
        or strength <= 0
    ):
        raise ValueError("invalid calibration counts or smoothing")
    mass = hist + strength * prior()
    return np.stack([frequencies(row) for row in mass])

"""Check both wire directions, including arbitrary nonzero signed networks."""

from __future__ import annotations

import os
import subprocess

import numpy as np
import pytest

from research.ans import ROWS, SYMBOLS, TOTAL
from research.layout import (
    LAYERS,
    MODEL_BYTES,
    ONE,
    RECORD,
    TAPS,
    Network,
    available,
    encode_bank,
    parse,
    read_records,
    serialize,
)


def bank():
    coeff = np.zeros((64, 10), dtype=np.int16)
    for i in range(1, 64):
        places = np.flatnonzero(available(i))
        coeff[i, places] = ONE // len(places)
        coeff[i, places[-1]] += ONE % len(places)
    return coeff


def tables():
    counts = np.ones((ROWS, SYMBOLS), np.uint16)
    counts[:, 32] = TOTAL - SYMBOLS + 1
    return counts


def networks():
    gen = np.random.default_rng(153)
    return [
        Network(
            tuple(
                (
                    gen.integers(-127, 128, size=(m, n), dtype=np.int8),
                    gen.integers(-4096, 4097, size=m, dtype=np.int32),
                )
                for m, n in LAYERS
            )
        )
        for _ in range(4)
    ]


def test_model_file():
    raw = serialize(bank(), networks(), tables())
    assert (len(raw), MODEL_BYTES, TAPS.itemsize, RECORD.itemsize) == (84332, 84332, 24, 56)
    assert serialize(*parse(raw)) == raw
    for altered in [
        raw[:-1],
        raw + b"a",
        raw[1:],
        b"a" + raw[1:],
        raw[:200] + bytes(200) + raw[400:],
    ]:
        with pytest.raises(ValueError):
            parse(altered)
    coeff = bank()
    coeff[1, 3] = 1
    with pytest.raises(ValueError):
        encode_bank(coeff)
    counts = tables()
    counts[3, 4] = 2
    with pytest.raises(ValueError):
        serialize(bank(), networks(), counts)
    with pytest.raises(ValueError):
        serialize(bank(), networks()[:2], tables())


def test_invalid_observations(tmp_path):
    n = Network.constant()
    p = tmp_path / "rows.bin"
    p.write_bytes(b"short")
    with pytest.raises(ValueError):
        read_records(p)
    a = np.zeros(5, RECORD)
    a["x"][2, 3] = -128
    with pytest.raises(ValueError):
        n.predict(a)
    a["x"] = 0
    a["exponent"] = 16
    with pytest.raises(ValueError):
        n.predict(a)


def test_saturated_signed_output():
    a = np.zeros(3, RECORD)
    a["exponent"] = [0, 4, 15]
    a["base8"] = 100
    n = Network.constant(-2)
    n.layers[-1][1][0] = 128
    assert n.predict(a).tolist() == [[101, -2], [108, 14], [16484, 58]]
    n.layers[-1][1][0] = -128
    assert n.predict(a).tolist() == [[100, -2], [92, 14], [0, 58]]


@pytest.mark.skipif("SWATH_SAMPLES" not in os.environ, reason="needs swath-samples binary")
def test_native_full_chip(tmp_path):
    def run(*args, check=True):
        return subprocess.run(
            [os.environ["SWATH_SAMPLES"], *map(str, args)], check=check, capture_output=True
        )

    m = tmp_path / "net.swn"
    t = tmp_path / "taps.bin"
    f = tmp_path / "filters.bin"
    d = tmp_path / "rows"
    raw = tmp_path / "chips.bin"
    # Every value uniquely identifies the coordinate, in interleaved order.
    pixels = np.arange(64 * 64 * 13, dtype="<u2").reshape(64, 64, 13)
    np.random.default_rng(141).shuffle(pixels.reshape(-1))
    pixels.tofile(raw)
    f.write_bytes(encode_bank(bank()))
    nets = networks()
    m.write_bytes(serialize(bank(), nets, tables()))
    run("taps", raw, t, 0, 17)
    taps = read_records(t, TAPS)
    assert len(taps) == 18432
    assert np.isin(taps["band"], [4, 5, 6, 10, 11, 12]).all()
    assert run("taps", raw, t, 0, 17, check=False).returncode != 0
    run("rows", raw, d, 0, 17, f)
    labels = []
    for group, n in enumerate(nets):
        p = d / f"{group}.bin"
        a = read_records(p)
        assert a.shape == ((6144, 12288, 16384, 18432)[group],)
        y = tmp_path / f"out{group}"
        run("estimate", m, group, p, y)
        got = np.fromfile(y, dtype="<i4").reshape(-1, 2)
        np.testing.assert_array_equal(got, n.predict(a))
        labels.append(a["value"])
        assert run("estimate", m, group, p, y, check=False).returncode != 0
    np.testing.assert_array_equal(np.sort(np.concatenate(labels)), np.arange(pixels.size))
    assert run("rows", raw, d, 0, 17, f, check=False).returncode != 0

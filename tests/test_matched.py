import os
import struct
import subprocess

import numpy as np
import pytest

pytest.importorskip("imagecodecs")
pytest.importorskip("zstandard")

from research import matched


def chip(seed, flat=False, peak=6101):
    rnd = np.random.default_rng(seed)
    a = rnd.integers(0, peak, (64, 64, 13), dtype="<u2")
    a[0, 0, 2] = 65535
    if flat:
        a[:, :] = a[0, 0]
    else:
        a[1:3] = a[0]
        a[:, 1] = a[:, 0]
    return b"synthetic-prefix" + a.tobytes()


@pytest.mark.parametrize("phase", range(4))
def test_transform_is_bijective(phase):
    rng = np.random.default_rng(72)
    for w, h in ((1, 1), (1, 21), (14, 1), (13, 13), (17, 11), (12, 19), (64, 63), (62, 64)):
        a = rng.integers(0, 65536, size=(6, h, w), dtype="<u2")
        a[:, ::4, ::3] = 65535
        a[:, 3::4, ::3] = 0
        result = matched.lifted(a, phase)
        assert np.array_equal(a[:, ::2, ::2], result[:, ::2, ::2])
        assert np.array_equal(matched.lifted(result, phase, True), a)


@pytest.mark.parametrize("lifting", [False, True])
@pytest.mark.parametrize("flat", [False, True])
def test_matched_codec(lifting, flat):
    data = chip(151, flat)
    encoded = matched.Matched(lifting).encode(data)
    assert matched.Matched(lifting).decode(encoded) == data


def test_mask_shape():
    with pytest.raises(ValueError, match="mask"):
        matched.expansion(b"123")
    with pytest.raises(ValueError, match="mask"):
        matched.expansion(b"\x01" + bytes(7))


@pytest.mark.skipif("SWATH_CLI" not in os.environ, reason="needs native CLI")
def test_phase_decisions_and_masks(tmp_path):
    seen = set()
    for seed in range(32):
        raw = chip(seed, peak=32)
        src, dst = tmp_path / "in.raw", tmp_path / f"{seed}.swp"
        src.write_bytes(raw[len(b"synthetic-prefix") :])
        subprocess.run(
            [os.environ["SWATH_CLI"], "raw", "64", "64", src, dst], check=True, capture_output=True
        )
        archive = dst.read_bytes()
        assert archive[44] & 12 == 12
        phase = archive[44] & 3
        seen.add(phase)
        n = 4 + struct.unpack_from("<I", matched.separate(raw)[0])[0]
        wire = matched.Matched(True).encode(raw)
        assert wire[n : n + 16] == archive[45:61]
        assert wire[n + 16] == phase
        assert matched.Matched(True).decode(wire) == raw
        if len(seen) == 4:
            break
    assert seen == set(range(4))

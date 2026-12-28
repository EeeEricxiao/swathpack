"""Keep the numerical examples and their byte offsets executable."""

import struct
import zlib

import pytest

from grid.tools import examples, inspect_event

WEIGHTS = examples.MODEL.read_bytes()
RIDGES = (examples.SAMPLES / "ridges.swp").read_bytes()


def test_red_prediction_in_the_lab():
    t = inspect_event.inspect(RIDGES, 128, 128, 3, WEIGHTS)
    assert t["mode"] == "coded" and not t["repeated"]
    assert (t["tile_index"], t["tile_start"], t["tile_stop"]) == (10, 144844, 159999)
    assert (t["events"], t["side_bytes"], t["entropy_bytes"]) == (23314, 67, 15088)
    assert t["tile_ideal_bits"] == pytest.approx(120672.939, abs=0.001)
    assert t["tile_entropy_overhead_bits"] == pytest.approx(31.061, abs=0.001)
    assert (t["band"], t["rank"], t["expert"], t["shift"]) == (3, 8192, 1, 2)
    assert t["guides"] == [2, 1] and t["slopes_q5"] == [33, 22, 0]
    assert (t["raw"], t["med"], t["plane"]) == (0, 617, 617)
    assert (t["mu8"], t["level"], t["row"], t["center"]) == (3379, 27, 275, 422)
    assert t["state_before"] == 51881141
    assert (t["slot"], t["symbol"], t["interval"]) == (9397, 29, [9372, 11273])
    assert (t["mass"], t["literal_bits"], t["literal"]) == (1901, 4, 5)
    assert t["refill_start"] == 149965 and t["refill_stop"] == 149966
    assert t["refill_hex"] == "55" and t["state_after"] == 48148933
    assert (t["prediction"], t["value"]) == (1689.5, 1484)
    assert t["ideal_bits"] == pytest.approx(8.107457)


def test_repeated_word_finds_anchor_in_another_grid():
    t = inspect_event.inspect(RIDGES, 130, 130, 8, WEIGHTS)
    assert t["repeated"] and t["anchor"] == [129, 128]
    assert t["footprint"] == [6, 5] and t["value"] == 1448
    other = inspect_event.inspect(RIDGES, 129, 128, 8, WEIGHTS)
    assert not other["repeated"]
    for field in ("rank", "slot", "center", "symbol", "value", "state_after"):
        assert t[field] == other[field]


def example():
    raw = struct.pack("<13H", *range(13))
    tile = b"\0" + raw
    head = (
        b"SWP1\r\n\x1a\n"
        + WEIGHTS[-4:]
        + struct.pack("<7I", 1, 1, 3, 2, len(tile), zlib.crc32(tile), zlib.crc32(raw))
        + b"abcde"
    )
    return head + struct.pack("<I", zlib.crc32(head)) + tile


def test_literal_with_two_sided_envelope():
    t = inspect_event.inspect(example(), 0, 0, 12, WEIGHTS)
    assert t["mode"] == "literal" and "ideal_bits" not in t
    assert t["word_offset"] == 74 and t["value"] == 12
    for args in ((1, 0, 0), (0, -1, 0), (0, 0, 13)):
        with pytest.raises(ValueError, match="outside"):
            inspect_event.inspect(example(), *args, WEIGHTS)
    with pytest.raises(ValueError, match="checksum"):
        inspect_event.inspect(example()[:-1] + b"!", 0, 0, 0, WEIGHTS)

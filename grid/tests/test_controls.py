"""Conformance at word-range, ring-reduction and constant-plane edge cases."""

import hashlib

import numpy as np
import pytest

from grid.research import controls, lifting, tune
from transfer.bench import prefix


@pytest.mark.parametrize("case", ["zero", "one", "high", "mixed", "impulse"])
@pytest.mark.parametrize("direction", ["horizontal", "vertical"])
def test_four_matched_transports(case, direction):
    a = np.zeros((64, 64, 13), np.uint16)
    if case == "one":
        a[:] = 4
    if case == "high":
        a[:] = 65535
    if case == "impulse":
        a[1, 7, 3] = 1
        a[-1, -1, 8] = 65535
    if case == "mixed":
        a[:] = np.random.default_rng(71).integers(65536, size=a.shape)
        a[:, 1::2, 4:7] = a[:, ::2, 4:7]
    raw = prefix() + a.astype("<u2").tobytes()
    methods = {m: controls.Profile(m, 7, direction) for m in controls.KINDS}
    bodies = {name: spec.encode(raw) for name, spec in methods.items()}
    for k, payload in bodies.items():
        assert methods[k].decode(payload) == raw
    packed = controls.select(bodies)
    assert min(len(p) for p in bodies.values()) + 1 == len(packed)
    assert controls.decode_selected(packed, methods) == raw


def test_original_jxl_replication():
    from research.controls import candidates

    rng = np.random.default_rng(551)
    raw = prefix() + rng.integers(65536, size=(64, 64, 13), dtype="<u2").tobytes()
    previous = candidates()["jpegxl-vertical-9"]
    current = controls.Profile("plain", 9, "vertical", "fixed")
    assert current.encode(raw) == previous.encode(raw)
    assert previous.decode(current.encode(raw)) == raw


def test_ties_and_incomplete_controls():
    data = dict.fromkeys(controls.KINDS, b"a")
    assert controls.select(data) == b"\0a"
    del data["grid"]
    with pytest.raises(ValueError, match="missing"):
        controls.select(data)
    with pytest.raises(ValueError):
        controls.decode_selected(b"\x04", {})
    with pytest.raises(ValueError):
        controls.Profile("shift", 7, "native")
    with pytest.raises(ValueError):
        controls.Profile("plain", 8, "vertical")


def test_zero_length_and_irregular_shapes():
    with pytest.raises(ValueError):
        lifting.retained(1, 64)
    with pytest.raises(ValueError):
        lifting.retained(1 << 14, 14)
    with pytest.raises(ValueError):
        lifting.transform(np.zeros((13, 16, 16), np.uint16))
    a = np.zeros((64, 64, 13), np.uint16)
    meta, stacks = lifting.transform(a)
    with pytest.raises(ValueError):
        lifting.restore(meta, stacks[:-1], a.shape[:2])
    for k in range(len(meta.pack())):
        with pytest.raises(ValueError):
            lifting.Side.read(meta.pack()[:k], (64, 64), True)


def test_selection_tables_and_order():
    choices = tune.load()
    assert len(controls.candidates()) == 51
    sample = tune.positions()
    assert len(sample) == len(set(sample)) == 90
    for i in range(45):
        ranks = sorted(
            range(36 * i, 36 * i + 36),
            key=lambda n: hashlib.sha256(f"SwathPack/grid/tune/v1/{n}".encode("ascii")).digest(),
        )
        assert sorted(ranks[:2]) == sample[2 * i : 2 * i + 2]
    assert set(choices) == set(controls.KINDS)
    assert {k: v.kind for k, v in choices.items()} == {k: k for k in controls.KINDS}
    with pytest.raises(ValueError):
        tune.winners({})

"""Shared conformance vector with Rust and all coarse-scale boundaries."""

import itertools
import zlib

from research.ans import ROWS, SYMBOLS, TOTAL, Reader, context, event, pack


def test_shared_rust_vector():
    tables = []
    for r in range(ROWS):
        counts = [1] * SYMBOLS
        counts[r % SYMBOLS] += TOTAL - SYMBOLS
        tables.append(list(itertools.accumulate(counts, initial=0)))
    n = 0
    examples = []
    for level in range(-20, 69):
        for i in range(8):
            for group in range(4):
                n = (1664525 * n + 1013904223) % 2**32
                ctx = context(group, 2048 * 8 + i, level)
                value = n % 65536 if i % 2 == 0 else 2048 + (n >> 26) - 32
                examples.append((ctx, value))
    data = pack(tables, [event(c, y) for c, y in examples])
    assert (len(data), zlib.crc32(data)) == (8834, 0xD17ADB09)
    reader = Reader(tables, data)
    for c, value in examples:
        assert reader.read(c) == value
    reader.finish()

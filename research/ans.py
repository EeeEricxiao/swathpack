"""Scalar specification for the integer entropy path. No native extension needed."""

from __future__ import annotations

import bisect
from collections.abc import Iterable, Sequence
from typing import NamedTuple

R = 32
ESCAPE = 65
SYMBOLS = 66
ROWS = 4 * 28 * 5
TOTAL = 1 << 15
MIN = 1 << 23
MAX = MIN * 256


class Context(NamedTuple):
    row: int
    sign: int
    center: int
    k: int


class Event(NamedTuple):
    row: int
    symbol: int
    k: int
    literal: int


def context(group: int, mu8: int, level: int) -> Context:
    if not 0 <= group < 4:
        raise ValueError("bad group")
    mean = min(max(mu8, 0), 65535 * 8)
    center = (mean + 4) // 8
    level = min(max(level, -16), 63)
    k = max(level // 4 - 2, 0)
    frac = mean - 8 * center
    if k:
        frac = (frac + 4 + 2 ** (k - 1)) // (2**k)
    row = group * 140 + (level - 4 * k + 16) * 5 + abs(frac)
    return Context(row, 1 if frac >= 0 else -1, center, k)


def event(ctx: Context, y: int) -> Event:
    if not 0 <= y <= 65535:
        raise ValueError("not an unsigned word")
    step = 2**ctx.k
    q, low = divmod(y - ctx.center + step // 2, step)
    if abs(q) > R:
        return Event(ctx.row, ESCAPE, 16, y)
    return Event(ctx.row, R + ctx.sign * q, ctx.k, low)


def pack(tables: Sequence[Sequence[int]], events: Iterable[Event]) -> bytes:
    """tables[i][s] is the cumulative mass below symbol s in context i."""
    state = MIN
    stack = bytearray()
    for row, symbol, k, low in reversed(list(events)):
        while state * 2**k >= MAX:
            state, byte = divmod(state, 256)
            stack.append(byte)
        state = state * 2**k + low
        cdf = tables[row]
        start = cdf[symbol]
        mass = cdf[symbol + 1] - start
        if not (0 < mass <= TOTAL):
            raise ValueError("bad frequencies")
        while state * TOTAL >= MAX * mass:
            state, byte = divmod(state, 256)
            stack.append(byte)
        quotient, slot = divmod(state, mass)
        state = quotient * TOTAL + start + slot
    return state.to_bytes(4, "little") + stack[::-1]


class Reader:
    def __init__(self, tables: Sequence[Sequence[int]], data: bytes):
        self.tables = tables
        self.data = data
        self.index = 4
        self.state = int.from_bytes(data[:4], "little")
        if len(data) < 4 or not MIN <= self.state < MAX:
            raise ValueError("bad initial state")

    def normalize(self):
        while self.state < MIN:
            if self.index >= len(self.data):
                raise ValueError("early end of message")
            self.state = self.state * 256 + self.data[self.index]
            self.index += 1

    def read(self, ctx: Context) -> int:
        cdf = self.tables[ctx.row]
        head, slot = divmod(self.state, TOTAL)
        symbol = bisect.bisect_right(cdf, slot) - 1
        self.state = head * (cdf[symbol + 1] - cdf[symbol]) + slot - cdf[symbol]
        self.normalize()
        step = 2 ** (16 if symbol == ESCAPE else ctx.k)
        self.state, bits = divmod(self.state, step)
        self.normalize()
        if symbol == ESCAPE:
            if event(ctx, bits).symbol != ESCAPE:
                raise ValueError("unnecessary escape")
            return bits
        result = ctx.center + ctx.sign * (symbol - R) * step + bits - step // 2
        if not 0 <= result <= 65535:
            raise ValueError("impossible residual")
        return result

    def finish(self):
        if self.index != len(self.data) or self.state != MIN:
            raise ValueError("wrong terminal state")

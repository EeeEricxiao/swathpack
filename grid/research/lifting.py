"""A NumPy specification of the grid maps and reversible spectral predictor.

This code neither links to Rust nor reads trained parameters. The JPEG XL
control and independent stream reader share these geometry primitives.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

FAMILIES = ((2, 1, 3, 7), (4, 5, 6, 12, 10, 11), (0, 8, 9))
GUIDES = (
    (1, 2, 3),
    (2,),
    (),
    (2, 1),
    (3, 7, 2),
    (4, 7, 3),
    (5, 7, 4),
    (2, 3, 1),
    (12, 0, 7),
    (8, 0, 10),
    (12, 4, 7),
    (10, 12, 4),
    (6, 7, 5),
)


def trailing(plane):
    values = int(np.bitwise_or.reduce(plane, axis=None))
    return min(15, (values & -values).bit_length() - 1) if values else 15


def repeated(line):
    axes = tuple(range(1, line.ndim))
    flags = np.r_[False, np.all(line[1:] == line[:-1], axis=axes)]
    return int.from_bytes(np.packbits(flags, bitorder="little").tobytes(), "little")


def masks(block):
    return repeated(block.swapaxes(0, 1)), repeated(block)


def retained(mask, n):
    if not 1 <= n <= 64 or mask & 1 or mask < 0 or mask >> n:
        raise ValueError("invalid grid mask")
    return np.array([i for i in range(n) if not (mask >> i) & 1], np.intp)


@dataclass(frozen=True)
class Footprints:
    shape: tuple[int, int]
    y: np.ndarray
    x: np.ndarray
    dy: np.ndarray
    dx: np.ndarray

    @classmethod
    def make(cls, flags, shape):
        h, w = shape
        y = retained(flags[1], h)
        x = retained(flags[0], w)
        return cls((h, w), y, x, np.diff(np.r_[y, h]), np.diff(np.r_[x, w]))

    def sample(self, full, band):
        return full[:, :, band][np.ix_(self.y, self.x)]

    def project(self, full, band):
        """Average each earlier, expanded plane over the current rectangles."""
        links = GUIDES[band]
        out = np.zeros((len(self.y), len(self.x), 3), np.int64)
        if not links:
            return out
        source = full[:, :, links].astype(np.int64, copy=False)
        vertical = np.add.reduceat(source, self.y, axis=0)
        sums = np.add.reduceat(vertical, self.x, axis=1)
        size = self.dy[:, None, None] * self.dx[None, :, None]
        out[:, :, : len(links)] = (sums + size // 2) // size
        return out

    def expand(self, plane):
        return np.repeat(np.repeat(plane, self.dy, axis=0), self.dx, axis=1)


def det(matrix):
    """Explicit Python integer arithmetic, including the large cofactors."""
    (a, b, c), (d, e, f), (g, h, i) = matrix.tolist()
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def fit(plane, guides):
    block = np.concatenate((guides, plane[:, :, None]), axis=2).astype(np.int64, copy=False)
    edges = np.vstack([np.diff(block, axis=k).reshape(-1, 4) for k in (0, 1)])
    gram = edges.T @ edges
    ridge = 1 + len(edges) * 6 + (int(gram.trace()) >> 10)
    system = gram[:3].copy()
    system[:, :3] += ridge * np.eye(3, dtype=np.int64)
    bits = max(0, int(abs(system).max()).bit_length() - 29)
    system >>= bits
    a = system[:, :3]
    denom = det(a)
    slope = np.zeros(3, dtype=np.int64)
    if denom > 0:
        for j in range(3):
            replaced = a.copy()
            replaced[:, j] = system[:, 3]
            n = det(replaced) * 32
            v = min(127, (abs(n) + denom // 2) // denom)
            slope[j] = v if n >= 0 else -v
    return slope


def offset(guides, weights):
    return (guides @ weights + 16) >> 5


@dataclass(frozen=True)
class Side:
    shift: int
    maps: tuple[tuple[int, int], ...]
    weights: np.ndarray
    spectral: bool

    def pack(self):
        meta = bytearray([0x90 | self.shift, 0])
        for i, group in enumerate(FAMILIES):
            for j, pattern in enumerate(self.maps[i]):
                if pattern:
                    meta[1] |= 1 << (2 * i + j)
                    meta.extend(struct.pack("<Q", pattern))
            if self.spectral:
                for band in group:
                    m = len(GUIDES[band])
                    meta.extend(self.weights[band, :m].astype("i1").tobytes())
        return bytes(meta)

    @classmethod
    def read(cls, data, shape, spectral):
        if len(data) < 2 or data[0] >> 4 != 9 or data[1] & 0xC0:
            raise ValueError("invalid grid tag")
        cursor = 2
        maps = []
        weights = np.zeros((13, 3), np.int64)
        for i, group in enumerate(FAMILIES):
            flags = [0, 0]
            for j in (0, 1):
                if data[1] & (1 << (2 * i + j)):
                    if len(data) - cursor < 8:
                        raise ValueError("missing mask")
                    flags[j] = struct.unpack_from("<Q", data, cursor)[0]
                    cursor += 8
                    if not flags[j]:
                        raise ValueError("empty mask")
            Footprints.make(flags, shape)
            maps.append(tuple(flags))
            if spectral:
                for band in group:
                    n = len(GUIDES[band])
                    if len(data) - cursor < n:
                        raise ValueError("truncated slopes")
                    weights[band, :n] = np.frombuffer(data, dtype="i1", count=n, offset=cursor)
                    cursor += n
        if np.any(weights == -128):
            raise ValueError("invalid slope")
        return cls(data[0] & 15, tuple(maps), weights, spectral), data[cursor:]


def transform(raster, spectral=True):
    """Return the charged side information and signed residual stacks."""
    if raster.dtype != np.uint16 or raster.ndim != 3 or raster.shape[2] != 13:
        raise ValueError("expected 13 unsigned word planes")
    shift = trailing(raster)
    maps = []
    full = (raster >> shift).astype(np.int64)
    weights = np.zeros((13, 3), np.int64)
    stacks = []
    for group in FAMILIES:
        flags = masks(full[:, :, group])
        maps.append(flags)
        cells = Footprints.make(flags, raster.shape[:2])
        planes = []
        for band in group:
            target = cells.sample(full, band)
            if spectral and GUIDES[band]:
                guides = cells.project(full, band)
                weights[band] = fit(target, guides)
                target = target - offset(guides, weights[band])
            planes.append(target)
        stacks.append(np.stack(planes))
    return Side(shift, tuple(maps), weights, spectral), stacks


def restore(side, stacks, shape):
    """Residuals may be furnished modulo 65536, allowing a uint16 carrier."""
    full = np.zeros((*shape, 13), np.int64)
    for flags, group, stack in zip(side.maps, FAMILIES, stacks, strict=True):
        cells = Footprints.make(flags, shape)
        if stack.shape != (len(group), len(cells.y), len(cells.x)):
            raise ValueError("wrong residual dimensions")
        for b, plane in zip(group, stack, strict=True):
            corrected = plane.astype(np.int64)
            if side.spectral and GUIDES[b]:
                corrected += offset(cells.project(full, b), side.weights[b])
            full[:, :, b] = cells.expand(corrected & 65535)
        if flags != masks(full[:, :, group]):
            raise ValueError("wrong masks")
    if int(full.max()) > 65535 >> side.shift:
        raise ValueError("shift overflow")
    restored = (full << side.shift).astype("<u2")
    if trailing(restored) != side.shift:
        raise ValueError("wrong shift")
    return restored

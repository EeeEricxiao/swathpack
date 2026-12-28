"""Separate CPU reader for SWN2 predictions and SWP1 archives.

Only the inner per-sample loop is compiled with Numba. Parsed geometry,
allocation bounds, directory checks and spectral pooling stay in Python.
The reader consumes packed bytes and a model, with no source pixels.
"""

from __future__ import annotations

import struct
import zlib

import numpy as np
from numba import njit

from . import lifting, model

LOWER = 1 << 23
LIMIT = 1 << 31
MAX_BYTES = 512 << 20
TAG = b"SWP1\r\n\x1a\n"


@njit(inline="always")
def clamp(x, lo, hi):
    return min(max(x, lo), hi)


@njit(inline="always")
def gradient(a, b, c):
    return clamp(a + b - c, min(a, b), max(a, b))


@njit(inline="always")
def lg(x):
    result = 0
    while x > 1:
        result += 1
        x >>= 1
    return result


@njit(inline="always")
def norm(x, e):
    return clamp((32 * x + ((1 << e) // 2)) >> e, -127, 127)


@njit(inline="always")
def scale(e):
    return clamp((e - 4) * 16, -127, 127)


@njit(inline="always")
def stencil(indices, i, width):
    y, x = divmod(i, width)
    if y == 0:
        indices[:] = i - 1
        indices[4] = max(0, i - 2)
    elif x == 0:
        indices[:] = i - width
        if width > 1:
            indices[3] += 1
        if y >= 2:
            indices[5] -= width
    else:
        # W,N,NW,NE,WW,NN,WWN,WNN
        north = i - width
        indices[0] = i - 1
        indices[1] = north
        indices[2] = north - 1
        indices[3] = north + int(x + 1 < width)
        indices[4] = i - min(2, x)
        indices[5] = i - min(2, y) * width
        indices[6] = north - min(2, x)
        indices[7] = indices[5] - 1


@njit(inline="always")
def mix(a, b, output):
    gate = clamp((output + 64) // 128, 0, 16)
    return a + ((8 * b - a) * gate + 8) // 16


@njit(cache=True, nogil=True)
def layer(inputs, matrix, bias, shift, out):
    # Shapes are determined and checked by model.parse. The largest
    # absolute partial sum fits in int32 even on hostile int8 activations.
    for k in range(len(bias)):
        total = np.int32(bias[k])
        for j in range(matrix.shape[1]):
            total = np.int32(total + inputs[j] * matrix[k, j])
        if shift:
            out[k] = clamp((total + (1 << (shift - 1))) >> shift, 0, 127)
        else:
            out[k] = total


@njit(inline="always")
def refill(state, pos, data):
    while state < LOWER:
        if pos >= len(data):
            raise ValueError("truncated entropy payload")
        state = state * 256 + int(data[pos])
        pos += 1
    return state, pos


@njit(cache=True, nogil=True, boundscheck=True)
def plane(
    width,
    band,
    group,
    guides,
    slopes,
    signal,
    net,
    table,
    state,
    pos,
    data,
    details,
):
    values = np.empty(len(signal), np.int64)
    errors = np.zeros(len(signal), np.int64)
    ix = np.empty(8, np.int64)
    f = np.zeros(64, np.int32)
    h1 = np.empty(48, np.int32)
    h2 = np.empty(32, np.int32)
    out = np.empty(4, np.int32)
    a = np.empty(8, np.int64)
    b = np.empty(8, np.int64)
    r = np.empty(8, np.int64)
    f[51 + band] = 96
    for j in range(3):
        f[44 + j] = slopes[j]
    for i in range(len(signal)):
        guide = signal[i]
        if i == 0:
            med = clamp(guide, 0, 65535)
            tangent = med
            raw = 0
            exponent = 10
        else:
            # Recompute a short window from scratch, independently of
            # the rolling sum used by the encoder.
            n = min(i - 1, 32)
            pad = max(0, 4 - n)
            history = pad * 8
            for j in range(i - n, i):
                history += abs(errors[j])
            exponent = lg((history + (n + pad) // 2) // (n + pad))
            stencil(ix, i, width)
            for j in range(8):
                a[j] = values[ix[j]]
                b[j] = signal[ix[j]]
                r[j] = a[j] - b[j]
            q = gradient(r[0], r[1], r[2])
            med = clamp(q + guide, 0, 65535)
            raw = gradient(a[0], a[1], a[2])
            lin = r[0] + r[1] - r[2]
            tangent = clamp(guide + lin, 0, 65535)
            ma = 0
            mb = 0
            for j in range(8):
                ma = max(ma, abs(a[j] - raw))
                mb = max(mb, abs(b[j] - guide))
            ea = lg(ma)
            eb = lg(mb)
            for j in range(8):
                f[j] = norm(r[j] - q, exponent)
                f[12 + j] = norm(errors[ix[j]], exponent)
                f[20 + j] = norm(a[j] - raw, ea)
                f[28 + j] = norm(b[j] - guide, eb)
            f[8] = norm(lin - q, exponent)
            f[9] = norm(r[0] + r[1] - 2 * q, exponent + 1)
            f[10] = norm(abs(r[0] - r[4]) + abs(r[1] - r[3]) + abs(r[2] - r[6]), exponent + 1)
            f[11] = norm(abs(r[1] - r[5]) + abs(r[0] - r[2]) + abs(r[2] - r[7]), exponent + 1)
            f[36] = norm(raw - med, exponent)
            f[37] = norm(tangent - med, exponent)
            for j in range(3):
                estimate = gradient(guides[ix[0], j], guides[ix[1], j], guides[ix[2], j])
                f[38 + j] = norm(guides[i, j] - estimate, exponent)
            f[41] = scale(ea)
            f[42] = scale(eb)
        f[43] = max(0, 32 - i) * 3
        light = lg(med)
        f[47] = clamp((light - 10) * 16 + ((med * 16) >> light), -127, 127)
        f[48] = scale(exponent)
        f[49] = 96 * int(i % width == 0)
        f[50] = 96 * int(i < width)
        layer(f, net[0][0], net[0][1], 8, h1)
        layer(h1, net[1][0], net[1][1], 7, h2)
        layer(h2, net[2][0], net[2][1], 0, out)
        center8 = mix(mix(med * 8, tangent, out[3]), raw, out[2])
        mu8 = clamp(center8 + ((np.int64(out[0]) << exponent) + 128) // 256, 0, 65535 * 8)
        level = clamp(4 * exponent + (out[1] + 256) // 512, -16, 63)

        center = (mu8 + 4) // 8
        k = max(0, level // 4 - 2)
        frac = mu8 - 8 * center
        if k:
            frac = (frac + 4 + (1 << (k - 1))) >> k
        row = group * 140 + (level - 4 * k + 16) * 5 + abs(frac)
        slot = state & 32767
        # Find the inclusive lower edge of the occupied interval.
        lo = 0
        hi = 66
        while hi > lo + 1:
            mid = (lo + hi) // 2
            if table[row, mid] > slot:
                hi = mid
            else:
                lo = mid
        mass = table[row, hi] - table[row, lo]
        state = (state >> 15) * mass + slot - table[row, lo]
        state, pos = refill(state, pos, data)
        bits = 16 if lo == 65 else k
        low = state & ((1 << bits) - 1)
        state, pos = refill(state >> bits, pos, data)
        width_code = 1 << k
        if lo == 65:
            y = low
            if abs((y - center + width_code // 2) // width_code) <= 32:
                raise ValueError("unnecessary residual escape")
        else:
            sign = 1 if frac >= 0 else -1
            y = center + sign * (lo - 32) * width_code + low - width_code // 2
        if not 0 <= y <= 65535:
            raise ValueError("invalid decoded word")
        values[i] = y
        if i:
            errors[i] = y - med
        if len(details):
            details[i, 0] = mu8
            details[i, 1] = level
            details[i, 2] = mass
            details[i, 3] = bits
            details[i, 4] = med
            details[i, 5] = raw
            details[i, 6] = tangent
    return values, state, pos


class Reader:
    """Use one set of inference parameters for any number of complete archives."""

    def __init__(self, weights):
        spectral, nets, freq = model.parse(weights)
        self.spectral = spectral
        self.identifier = int.from_bytes(weights[-4:], "little")
        self.table = np.cumsum(np.pad(freq, ((0, 0), (1, 0))), axis=1, dtype=np.int32)
        self.experts = [
            tuple((w.astype(np.int32), b.astype(np.int32)) for w, b in net.layers) for net in nets
        ]

    def tile(self, packed, w, h, trace=None):
        if not 1 <= w <= 64 or not 1 <= h <= 64 or not 5 <= len(packed) <= 26 * w * h + 1:
            raise ValueError("invalid tile extent")
        if packed[0] == 0:
            if len(packed) != 26 * w * h + 1:
                raise ValueError("wrong literal length")
            return packed[1:]
        if len(packed) > 26 * w * h:
            raise ValueError("oversized compressed tile")
        side, payload = lifting.Side.read(packed, (h, w), self.spectral)
        state = int.from_bytes(payload[:4], "little")
        if len(payload) < 4 or not LOWER <= state < LIMIT:
            raise ValueError("invalid entropy state")
        pos = 4
        data = np.frombuffer(payload, np.uint8)
        raster = np.zeros((h, w, 13), np.int64)
        for flags, group in zip(side.maps, lifting.FAMILIES, strict=True):
            cells = lifting.Footprints.make(flags, (h, w))
            rows, cols = len(cells.y), len(cells.x)
            for band in group:
                guides = (
                    cells.project(raster, band).reshape(-1, 3)
                    if self.spectral
                    else np.zeros((rows * cols, 3), np.int64)
                )
                slopes = side.weights[band]
                signal = lifting.offset(guides, slopes)
                expert = int(model.EXPERT[band])
                details = np.empty((len(signal) if trace is not None else 0, 7), np.int32)
                decoded, state, pos = plane(
                    cols,
                    band,
                    expert,
                    guides,
                    slopes,
                    signal,
                    self.experts[expert],
                    self.table,
                    state,
                    pos,
                    data,
                    details,
                )
                if trace is not None:
                    trace.append((band, cells, details))
                raster[:, :, band] = cells.expand(decoded.reshape(rows, cols))
            if lifting.masks(raster[:, :, group]) != flags:
                raise ValueError("noncanonical repetition map")
        if state != LOWER or pos != len(data):
            raise ValueError("wrong terminal state")
        if raster.max() > 65535 >> side.shift:
            raise ValueError("out of range")
        out = (raster << side.shift).astype("<u2")
        if lifting.trailing(out) != side.shift:
            raise ValueError("noncanonical shift")
        return out.tobytes()

    def unpack(self, packed, max_bytes=MAX_BYTES):
        if len(packed) < 32 or packed[:8] != TAG:
            raise ValueError("invalid archive")
        identifier, w, h, prefix, suffix = struct.unpack_from("<5I", packed, 8)
        if identifier != self.identifier or not w or not h:
            raise ValueError("wrong model or dimensions")
        if w * h * 26 + prefix + suffix > min(max_bytes, MAX_BYTES):
            raise ValueError("decoded size exceeds limit")
        count = ((w + 63) // 64) * ((h + 63) // 64)
        head = 28 + 12 * count
        check = head + prefix + suffix
        if (
            check + 4 > len(packed)
            or zlib.crc32(packed[:check]) != struct.unpack_from("<I", packed, check)[0]
        ):
            raise ValueError("bad directory checksum")
        raster = np.empty((h, w, 26), np.uint8)
        pointer = check + 4
        for i, (y, x) in enumerate((y, x) for y in range(0, h, 64) for x in range(0, w, 64)):
            stop, before, after = struct.unpack_from("<III", packed, 28 + 12 * i)
            end = check + 4 + stop
            tw, th = min(w - x, 64), min(h - y, 64)
            if end > len(packed) or not 5 <= end - pointer <= tw * th * 26 + 1:
                raise ValueError("invalid tile extent")
            stream = packed[pointer:end]
            if zlib.crc32(stream) != before:
                raise ValueError("bad packed checksum")
            raw = self.tile(stream, tw, th)
            if zlib.crc32(raw) != after:
                raise ValueError("bad decoded checksum")
            raster[y : y + th, x : x + tw] = np.frombuffer(raw, np.uint8).reshape(th, tw, 26)
            pointer = end
        if pointer != len(packed):
            raise ValueError("trailing bytes")
        return packed[head : head + prefix] + raster.tobytes() + packed[head + prefix : check]

"""Executable SWP1 decoder for cross-checks, using only Python and NumPy.

Start with the transmitted directory and a SWN1 file. No native codec,
GeoTIFF library, training code or original sample array participates.
Use the Rust implementation for production workloads.
"""

from __future__ import annotations

import argparse
import struct
import zlib
from pathlib import Path

import numpy as np

from . import ans, layout

MAGIC = b"SWP1\r\n\x1a\n"
MODEL = Path(__file__).resolve().parents[1] / "models" / "eurosat-v1.swn"
HEADER = struct.Struct("<8s5I")
ENTRY = struct.Struct("<3I")
MAX_FILE = 512 << 20

# Within each list, the list index is also the one-hot feature offset.
GROUPS = ((10, 11, 4, 5, 6, 12), (0, 8, 9), (3, 2, 1, 7))
REFS = (
    (4, 11),
    (2, 3),
    (3, 4),
    (4, 11),
    (11, 10),
    (10, 4),
    (5, 10),
    (12, 2),
    (12, 6),
    (),
    (),
    (10,),
    (6, 5),
)
TAPS = (-7, -5, -4, -3, -2, -1, 1, 3, 5, 7)


def sat(v):
    return max(-127, min(v, 127))


def log(v):
    return max(abs(v).bit_length() - 1, 0)


def norm(v, e):
    return sat((48 * v + ((1 << e) // 2)) // (1 << e))


def light(v):
    return sat(12 * log(v) - 120 + 12 * v // (1 << log(v)))


def trunc(a, b):
    # Regression features alone use signed truncation toward zero.
    return a // b if a >= 0 else -((-a) // b)


def neighbors(plane, x, y, d):
    if x == y == 0:
        return 0, 11, [0] * 8, [0] * 8
    # Fold missing directions at an edge. Top-row and left-column
    # neighborhoods collapse to one dimension, except for NE.
    if y == 0:
        w = plane[0][x - d]
        values = [w] * 8
        values[4] = plane[0][max(x - 2 * d, 0)]
    elif x == 0:
        values = [plane[y - d][0]] * 8
        if len(plane[0]) > d:
            values[3] = plane[y - d][d]
        values[5] = plane[max(y - 2 * d, 0)][0]
    else:
        xx, yy = max(x - 2 * d, 0), max(y - 2 * d, 0)
        right = x + d if x + d < len(plane[0]) else x
        values = [
            plane[y][x - d],
            plane[y - d][x],
            plane[y - d][x - d],
            plane[y - d][right],
            plane[y][xx],
            plane[yy][x],
            plane[y - d][xx],
            plane[yy][x - d],
        ]
    w, n, nw = values[:3]
    med = sorted((w, n, w + n - nw))[1]
    shift = log(max(abs(v - med) for v in values))
    return med, shift, values, [norm(v - med, shift) for v in values]


def raster(plane, refs, x, y, d):
    a, e, (w, n, nw, ne, ww, nn, nww, nnw), u = neighbors(plane, x, y, d)
    features = u + [
        norm(w + n - 2 * a, e),
        norm(w + n - nw - a, e),
        norm(abs(w - ww) + abs(nw - nww) + abs(ne - n), e + 1),
        norm(abs(n - nn) + abs(nw - nnw) + abs(w - nw), e + 1),
    ]
    for other in refs:
        b, f, nearby, v = neighbors(other, x, y, d)
        dot = sum(p * q for p, q in zip(u, v, strict=True))
        power = 512 + sum(q * q for q in v)
        z = other[y][x]
        err = norm(z - b, f)
        features += [
            err,
            norm(z - nearby[0], f),
            norm(z - nearby[1], f),
            *v[:4],
            light(z),
            sat(12 * (f - 6)),
            sat(trunc(32 * dot, power)),
            sat(trunc(err * dot, power)),
            sat(12 * (e - f)),
        ]
    features += [0] * (36 - len(features))
    features += [
        sat(12 * (e - 6)),
        light(a),
        96 * (x == 0),
        96 * (y == 0),
        64 * (x < 2 * d),
        64 * (y < 2 * d),
    ]
    return a * 8, e, features


def refine(bank, line, previous, refs, pos, vertical, reverse):
    left, right = min(pos, 7), min(len(line) - 1 - pos, 7)
    before, after = (right, left) if reverse else (left, right)
    offsets = [(-k if reverse else k) if -before <= k <= after else None for k in TAPS]
    coefficients = bank[8 * before + after]

    def estimate(row):
        acc = sum(
            c * row[pos + d] for c, d in zip(coefficients, offsets, strict=True) if d is not None
        )
        return min(8 * 65535, max(0, (acc + 1024) // 2048))

    base8 = estimate(line)
    center = (base8 + 4) // 8
    errors = [line[pos + d] - center if d is not None else 0 for d in offsets]
    spread = log(max(map(abs, errors)))
    radius = min(left, right)
    discount = 7 if radius >= 5 else 4 if radius >= 3 else 2 if radius >= 1 else 0
    e = max(0, spread - discount)
    values = [norm(v, spread) for v in errors] + [24 * (base8 - 8 * center), sat(12 * (spread - 6))]
    for row in (previous, *refs):
        if row is None:
            values += [0] * 6
            continue
        predicted = estimate(row)
        err = 8 * row[pos] - predicted
        magnitude = sat(12 * (log(err) - 4))
        values.extend([norm(err, e + 3), sat(8 * abs(err))])
        fraction = 24 * ((predicted + 4) % 8 - 4)
        if row is previous:
            values.extend([norm(row[pos] - center, spread), fraction, 96, magnitude])
        else:
            values.extend([magnitude, fraction, light(row[pos]), 96])
    values += [0] * (30 - len(values))
    values += [
        24 * (before - 3),
        24 * (after - 3),
        96 * vertical,
        96 * reverse,
        sat(12 * (e - 5)),
        light(center),
    ]
    values += [96 * (distance < cut) for distance in (before, after) for cut in (1, 3, 5)]
    return base8, e, values


def transpose(rows):
    return [list(column) for column in zip(*rows, strict=True)]


def axis(mask, length):
    if mask & 1 or mask >> length:
        raise ValueError("invalid line mask")
    # At coordinate p, subtract repeats seen at or before p.
    return [p - (mask % (2 << p)).bit_count() for p in range(length)]


class Decoder:
    """Validated model. All data-dependent state is local to one tile."""

    def __init__(self, weights: bytes):
        bank, networks, mass = layout.parse(weights)
        self.id = int.from_bytes(weights[-4:], "little")
        self.filters = bank.tolist()
        self.networks = [
            [(w.astype(np.int32), b.astype(np.int32)) for w, b in net.layers] for net in networks
        ]
        self.cdf = [[0] + row for row in np.cumsum(mass, dtype=np.int64, axis=1).tolist()]

    def predict(self, group, index, features):
        base8, e, v = features
        z = np.array(v + [96 * (i == index) for i in range(6)], dtype=np.int32)
        for (w, b), shift in zip(self.networks[group], (8, 7, 0), strict=True):
            z = w @ z + b
            if shift:
                z = np.clip((z + (1 << (shift - 1))) >> shift, 0, 127)
        location, scale = z.tolist()
        mean = base8 + ((location * (1 << e) + 128) // 256)
        return ans.context(group, mean, 4 * e + (scale + 256) // 512)

    def planes(self, width, height, phase, stream):
        found = {}
        reader = ans.Reader(self.cdf, stream)
        for group, bands in enumerate(GROUPS):
            step = 2 if group == 0 else 1
            for index, band in enumerate(bands):
                plane = [[None] * width for _ in range(height)]
                refs = [found[other] for other in REFS[band]]
                for y in range(0, height, step):
                    for x in range(0, width, step):
                        ctx = raster(plane, refs, x, y, step)
                        plane[y][x] = reader.read(self.predict(group, index, ctx))
                if group == 0:
                    for vertical in (False, True):
                        reverse = bool(phase & (2 if vertical else 1))
                        lines = transpose(plane) if vertical else plane[::2]
                        others = [transpose(ref) if vertical else ref[::2] for ref in refs]
                        odd = range(1, len(lines[0]), 2)
                        for pos in odd[::-1] if reverse else odd:
                            previous = None
                            for i, line in enumerate(lines):
                                ctx = refine(
                                    self.filters,
                                    line,
                                    previous,
                                    [r[i] for r in others],
                                    pos,
                                    vertical,
                                    reverse,
                                )
                                line[pos] = reader.read(self.predict(3, index, ctx))
                                previous = line
                        if vertical:
                            plane = transpose(lines)
                found[band] = plane
        reader.finish()
        return np.stack([np.array(found[b], dtype="<u2") for b in range(13)], axis=2)

    def tile(self, payload, width, height):
        raw_size = width * height * 26
        if not payload or not (1 <= width <= 64 and 1 <= height <= 64):
            raise ValueError("missing or invalid tile")
        flag = payload[0]
        if flag == 0:
            if len(payload) != raw_size + 1:
                raise ValueError("wrong literal size")
            return np.frombuffer(payload[1:], dtype="<u2").reshape(height, width, 13)
        if flag >> 4 != 8 or len(payload) > raw_size:
            raise ValueError("invalid coded tile")
        idx = 1
        axes = []
        for present, length in ((flag & 4, width), (flag & 8, height)):
            mask = 0
            if present:
                if idx + 8 > len(payload):
                    raise ValueError("truncated line mask")
                mask = int.from_bytes(payload[idx : idx + 8], "little")
                if not mask:
                    raise ValueError("redundant line mask")
                idx += 8
            axes.append(axis(mask, length))
        x, y = axes
        data = self.planes(x[-1] + 1, y[-1] + 1, flag & 3, payload[idx:])
        return data[np.ix_(y, x)]

    def unpack(self, data: bytes, *, limit: int = MAX_FILE):
        if len(data) < HEADER.size:
            raise ValueError("truncated header")
        signature, model_id, w, h, prefix, suffix = HEADER.unpack_from(data)
        if signature != MAGIC or model_id != self.id:
            raise ValueError("wrong signature or model")
        if min(w, h) == 0 or w * h * 26 + prefix + suffix > min(limit, MAX_FILE):
            raise ValueError("invalid decoded length")
        columns = (w + 63) // 64
        first = HEADER.size + ENTRY.size * columns * ((h + 63) // 64)
        check = first + prefix + suffix
        if check + 4 > len(data) or zlib.crc32(data[:check]) != int.from_bytes(
            data[check : check + 4], "little"
        ):
            raise ValueError("directory checksum mismatch")
        tail = memoryview(data)[check + 4 :]
        directory = memoryview(data)[HEADER.size : first]
        last = 0
        for i, (end, packed_crc, _) in enumerate(ENTRY.iter_unpack(directory)):
            x, y = (i % columns) * 64, (i // columns) * 64
            budget = min(64, w - x) * min(64, h - y) * 26 + 1
            if not 5 <= end - last <= budget or end > len(tail):
                raise ValueError("bad tile length")
            if zlib.crc32(tail[last:end]) != packed_crc:
                raise ValueError("bad tile checksum")
            last = end
        if last != len(tail):
            raise ValueError("trailing bytes")

        out = np.empty((h, w, 13), dtype="<u2")
        start = 0
        for i, (end, _, raw_crc) in enumerate(ENTRY.iter_unpack(directory)):
            x, y = (i % columns) * 64, (i // columns) * 64
            patch = self.tile(tail[start:end], min(64, w - x), min(64, h - y))
            if zlib.crc32(patch.astype("<u2", copy=False).tobytes()) != raw_crc:
                raise ValueError("bad decoded checksum")
            out[y : y + 64, x : x + 64] = patch
            start = end
        return data[first : first + prefix] + out.tobytes() + data[first + prefix : check]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model", type=Path, default=MODEL)
    a = p.parse_args()
    if (
        a.input.stat().st_size > MAX_FILE + (8 << 20)
        or a.model.stat().st_size != layout.MODEL_BYTES
    ):
        raise ValueError("invalid archive or model size")
    plain = Decoder(a.model.read_bytes()).unpack(a.input.read_bytes())
    with a.output.open("xb") as stream:
        stream.write(plain)
    print(f"verified {len(plain)} bytes")


if __name__ == "__main__":
    main()

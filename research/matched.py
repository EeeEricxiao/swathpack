"""Match SwathPack's image-specific preprocessing before lossless JPEG XL.

The comparison is fixed to the strongest external profile on the tuning
panel. The second hybrid shares the 1,280-byte filter bank only. No
neural activations or rANS tables are used in either hybrid.
"""

from __future__ import annotations

import argparse
import struct
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from .controls import BANDS, Control, planes, render, separate, split
from .layout import OFFSETS, parse
from .measure import run
from .reference import MODEL

MED = [10, 11, 4, 5, 6, 12]
OTHER = [0, 1, 2, 3, 7, 8, 9]
JXL = Control("jpegxl", "vertical", effort=9)
FLAT = "trim-jxl"
LIFT = "lift-jxl"


def trim(a):
    """Transmit both 64-bit masks in full even if they contain only zeros."""
    rows = np.r_[False, np.all(a[1:] == a[:-1], axis=(1, 2))]
    cols = np.r_[False, np.all(a[:, 1:] == a[:, :-1], axis=(0, 2))]
    masks = np.packbits(np.stack([cols, rows]), bitorder="little")
    return masks.tobytes(), planes(a[~rows][:, ~cols])


def expansion(mask):
    repeated = np.unpackbits(np.frombuffer(mask, "u1"), bitorder="little")
    if len(repeated) != 64 or repeated[0]:
        raise ValueError("malformed expansion mask")
    return np.cumsum(1 - repeated, dtype=np.int64) - 1


def direction(a):
    """Evaluate the two integer stencil errors for odd interior positions."""
    if a.shape[-1] < 7:
        return 0
    x = np.arange(3, a.shape[-1] - 3, 2)
    ll, left, mid, right, rr = (a[..., x + k] for k in (-3, -1, 0, 1, 3))
    err = mid * 20 - (left + right) * 12 + (ll + rr) * 2
    skew = (left - right) * 3 - (ll - rr) * 2
    return int(abs(err + skew).sum() < abs(err - skew).sum())


@cache
def bank():
    return parse(MODEL.read_bytes())[0].astype(np.int64)


def transform(values, reverse, inverse):
    """Replace odd positions on the last axis with folded signed errors.

    Both sides read reconstructed earlier details. As the forward path
    never changes the source, the result can be checked independently.
    """
    n = values.shape[-1]
    output = values.copy()
    inputs = output if inverse else values
    step = -1 if reverse else 1
    for p in range(1, n, 2)[::step]:
        low, high = min(p, 7), min(n - p - 1, 7)
        code = 8 * high + low if reverse else 8 * low + high
        offsets = OFFSETS * step
        valid = (offsets >= -low) & (offsets <= high)
        acc = inputs[..., p + offsets[valid]] @ bank()[code, valid]
        mean = (np.clip((acc + 1024) // 2048, 0, 8 * 65535) + 4) // 8
        v = values[..., p]
        if inverse:
            output[..., p] = (mean + ((v >> 1) ^ -(v & 1))) & 65535
        else:
            delta = ((v - mean + 32768) & 65535) - 32768
            output[..., p] = (delta << 1) ^ (delta >> 31)
    return output


def lifted(a, phase, inverse=False):
    data = a.astype(np.int64, copy=True)
    if not inverse:
        data = transform(data.transpose(0, 2, 1), phase & 2, False).transpose(0, 2, 1)
    data[:, ::2] = transform(data[:, ::2], phase & 1, inverse)
    if inverse:
        data = transform(data.transpose(0, 2, 1), phase & 2, True).transpose(0, 2, 1)
    return data.astype("<u2")


def encode_stack(a):
    c, h, w = a.shape
    return JXL.compress(np.ascontiguousarray(a.reshape(c * h, w)))


def decode_stack(payload, c, h, w):
    a = JXL.decompress(payload)
    if a.shape != (c * h, w) or a.dtype.kind != "u" or a.max() > 65535:
        raise ValueError("wrong JPEG XL dimensions or dtype")
    return a.reshape(c, h, w)


@dataclass(frozen=True)
class Matched:
    lifting: bool

    def encode(self, raw):
        header, a = separate(raw)
        masks, pixels = trim(a)
        prefix = header + masks
        if not self.lifting or min(pixels.shape[1:]) < 2:
            return prefix + encode_stack(pixels)
        medium = pixels[MED].astype(np.int64)
        phase = direction(medium) + 2 * direction(medium.transpose(0, 2, 1))
        grid = lifted(medium, phase)
        streams = [
            encode_stack(array)
            for array in (pixels[OTHER], grid[:, ::2, ::2], grid[:, ::2, 1::2], grid[:, 1::2])
        ]
        return prefix + struct.pack("<BIII", phase, *map(len, streams[:3])) + b"".join(streams)

    def decode(self, packed):
        header, tail = split(packed)
        x, y = expansion(tail[:8]), expansion(tail[8:16])
        body = tail[16:]
        w, h = int(x[-1]) + 1, int(y[-1]) + 1
        if not self.lifting or min(w, h) < 2:
            pixels = decode_stack(body, BANDS, h, w)
        else:
            phase, a, b, c = struct.unpack_from("<BIII", body)
            if phase > 3 or min(a, b, c) <= 0 or 13 + a + b + c >= len(body):
                raise ValueError("bad JPEG XL segment boundaries")
            pixels = np.empty((BANDS, h, w), dtype="<u2")
            grid = np.empty((len(MED), h, w), dtype="<u2")
            cursor = 13
            pixels[OTHER] = decode_stack(body[cursor : cursor + a], len(OTHER), h, w)
            cursor += a
            grid[:, ::2, ::2] = decode_stack(
                body[cursor : cursor + b], 6, (h + 1) // 2, (w + 1) // 2
            )
            cursor += b
            grid[:, ::2, 1::2] = decode_stack(body[cursor : cursor + c], 6, (h + 1) // 2, w // 2)
            cursor += c
            grid[:, 1::2] = decode_stack(body[cursor:], 6, h // 2, w)
            pixels[MED] = lifted(grid, phase, inverse=True)
        return header + render(pixels[:, y][:, :, x].transpose(1, 2, 0))


def methods():
    return {FLAT: Matched(False), LIFT: Matched(True)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--role", choices=["validation", "test"], default="validation")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    run(a.root, a.dest, a.role, a.workers, matched=methods())


if __name__ == "__main__":
    main()

"""Lossless JPEG XL controls for these fixed 64 × 64 × 13 TIFFs.

These research adapters accept trusted study inputs. All have a separate
decoder consuming only the emitted bytes and a fixed profile. The same
spectral lifting and side information are available to JPEG XL.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import imagecodecs as ic
import numpy as np

from research.controls import Control, planes, render, separate, split

from .lifting import FAMILIES, Side, restore, trailing, transform

KINDS = ("plain", "shift", "grid", "spectral")
SELECT = "select"
SHAPE = (64, 64, 13)


@dataclass(frozen=True)
class Profile:
    kind: str
    effort: int = 9
    layout: str = "vertical"
    depth: str = "adapt"

    def __post_init__(self):
        if self.kind not in KINDS or self.effort not in (7, 9, 10):
            raise ValueError("unknown JPEG XL configuration")
        if self.layout not in {"vertical", "horizontal", "native", "planar", "independent"}:
            raise ValueError("invalid layout")
        if self.kind != "plain" and self.layout not in {"vertical", "horizontal"}:
            raise ValueError("grid modes need a single stack per resolution")
        if self.depth not in {"adapt", "fixed"}:
            raise ValueError("invalid precision")
        if self.layout in {"native", "planar", "independent"} and self.depth != "fixed":
            raise ValueError("use full precision for direct image modes")

    @property
    def name(self):
        return f"{self.kind}-{self.layout}-{self.depth}-{self.effort}"

    def compress(self, stack):
        # One two-dimensional monochrome stream per stack.
        channels, h, w = stack.shape
        if self.layout == "horizontal":
            flat = stack.transpose(1, 0, 2).reshape(h, channels * w)
        else:
            flat = stack.reshape(channels * h, w)
        bits = 16 if self.depth == "fixed" else max(9, int(flat.max()).bit_length())
        return ic.jpegxl_encode(
            np.ascontiguousarray(flat),
            lossless=True,
            effort=self.effort,
            bitspersample=bits,
            numthreads=1,
        )

    def decompress(self, data, channels):
        flat = ic.jpegxl_decode(data, numthreads=1)
        if flat.ndim != 2 or flat.dtype != np.uint16:
            raise ValueError("unexpected JPEG XL word plane")
        h, w = flat.shape
        if self.layout == "horizontal":
            return flat.reshape(h, channels, w // channels).transpose(1, 0, 2)
        return flat.reshape(channels, h // channels, w)

    def encode(self, raw):
        if self.layout in {"native", "planar", "independent"}:
            return Control("jpegxl", self.layout, effort=self.effort).encode(raw)
        header, raster = separate(raw)
        if self.kind == "plain":
            return header + self.compress(planes(raster))
        if self.kind == "shift":
            shift = trailing(raster)
            return header + bytes([shift]) + self.compress(planes(raster >> shift))
        spectral = self.kind == "spectral"
        side, stacks = transform(raster, spectral)
        offsets = []
        streams = []
        for stack in stacks:
            if spectral:
                # Rotate the ring of unsigned words so the smallest signed
                # residual goes to zero. Transmit one offset per band.
                base = stack.min(axis=(1, 2), keepdims=True)
                offsets.append((base & 65535).astype("<u2").tobytes())
                stack = (stack - base) & 65535
            streams.append(self.compress(stack.astype("<u2")))
        sizes = struct.pack("<II", len(streams[0]), len(streams[1]))
        return header + side.pack() + b"".join(offsets) + sizes + b"".join(streams)

    def decode(self, payload):
        if self.layout in {"native", "planar", "independent"}:
            return Control("jpegxl", self.layout, effort=self.effort).decode(payload)
        header, raw = split(payload)
        if self.kind in {"plain", "shift"}:
            shift = 0
            if self.kind == "shift":
                shift, raw = raw[0], raw[1:]
            if shift > 15:
                raise ValueError("invalid shift")
            stack = self.decompress(raw, 13)
            return header + render(stack.transpose(1, 2, 0).astype(np.int32) << shift)

        spectral = self.kind == "spectral"
        side, data = Side.read(raw, SHAPE[:2], spectral)
        if spectral:
            bases = np.frombuffer(data, "<u2", count=13).astype(np.int64)
            data = data[26:]
        if len(data) < 8:
            raise ValueError("missing group lengths")
        a, b = struct.unpack_from("<II", data)
        data = data[8:]
        if not a or not b or a + b >= len(data):
            raise ValueError("invalid group lengths")
        stacks = []
        cursor = 0
        for group, body in zip(FAMILIES, (data[:a], data[a : a + b], data[a + b :]), strict=True):
            stack = self.decompress(body, len(group))
            if spectral:
                stack = stack + bases[cursor : cursor + len(group), None, None]
                cursor += len(group)
            stacks.append(stack)
        return header + render(restore(side, stacks, SHAPE[:2]))


def candidates():
    items = [
        Profile(kind, effort, layout, depth)
        for kind in KINDS
        for layout in ("vertical", "horizontal")
        for effort in (7, 9, 10)
        for depth in ("fixed", "adapt")
    ]
    items.extend(
        Profile("plain", 9, layout, "fixed") for layout in ("native", "planar", "independent")
    )
    return {p.name: p for p in items}


def select(payloads):
    """Charge one byte to select the smallest of four entire encoded files."""
    if set(payloads) != set(KINDS) or not all(payloads.values()):
        raise ValueError("missing candidate")
    best = min(range(len(KINDS)), key=lambda i: len(payloads[KINDS[i]]))
    return bytes([best]) + payloads[KINDS[best]]


def decode_selected(data, profiles):
    if not data or data[0] >= len(KINDS):
        raise ValueError("unknown file-level choice")
    return profiles[KINDS[data[0]]].decode(data[1:])

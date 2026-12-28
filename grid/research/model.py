"""SWN2 integer predictor, observation records and canonical byte layout."""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass

import numpy as np

from research.ans import ROWS, SYMBOLS, TOTAL
from research.layout import require

WIDTH = 64
SIGNATURE = b"SWN2\r\n\x1a\n"
LAYERS = ((48, WIDTH), (32, 48), (4, 32))
NETWORK_BYTES = sum(out * (n + 4) for out, n in LAYERS)
MODEL_BYTES = 12 + 4 * NETWORK_BYTES + 2 * ROWS * SYMBOLS + 4
RECORD = np.dtype(
    [
        ("x", "i1", (WIDTH,)),
        ("med", "<u2"),
        ("raw", "<u2"),
        ("plane", "<u2"),
        ("value", "<u2"),
        ("exponent", "u1"),
        ("band", "u1"),
        ("group", "u1"),
        ("reserved", "u1"),
    ]
)
EXPERT = np.array([3, 1, 0, 1, 2, 2, 2, 2, 3, 3, 3, 3, 2], dtype="u1")


def check_rows(rows, group=None):
    if rows.dtype != RECORD or rows.ndim != 1 or not len(rows):
        raise ValueError("expected nonempty grid training records")
    if (
        np.any(rows["x"] == -128)
        or np.any(rows["band"] >= 13)
        or np.any(rows["exponent"] > 15)
        or np.any(rows["reserved"])
        or not np.array_equal(rows["group"], EXPERT[rows["band"]])
        or (group is not None and np.any(rows["group"] != group))
    ):
        raise ValueError("invalid observation")


def mix(first, second, output):
    g = ((output + 64) >> 7).clip(0, 16)
    return first + (((second.astype(np.int32) * 8 - first) * g + 8) >> 4)


@dataclass(frozen=True)
class Network:
    layers: tuple[tuple[np.ndarray, np.ndarray], ...]

    def __post_init__(self):
        for (w, b), (m, n) in zip(self.layers, LAYERS, strict=True):
            require(w, (m, n), -127, 127)
            require(b, (m,), -(1 << 20), 1 << 20)

    @classmethod
    def constant(cls, log_quarters: int = 0):
        """Prediction at the spatial center with a groupwise scale offset."""
        layers = tuple((np.zeros((m, n), np.int8), np.zeros(m, np.int32)) for m, n in LAYERS)
        layers[-1][1][1] = log_quarters * 512
        return cls(layers)

    def encode(self):
        return b"".join(
            w.astype("i1").tobytes() + b.astype("<i4").tobytes() for w, b in self.layers
        )

    def predict(self, rows):
        """Independent integer path. Avoid uint16 arithmetic on the residual."""
        check_rows(rows)
        x = rows["x"].astype(np.int32)
        for (w, b), shift in zip(self.layers, (8, 7, 0), strict=True):
            x = x @ w.astype(np.int32).T + b.astype(np.int32)
            if shift:
                x = np.clip((x + (1 << (shift - 1))) >> shift, 0, 127)

        center = mix(rows["med"].astype(np.int32) * 8, rows["plane"], x[:, 3])
        center = mix(center, rows["raw"], x[:, 2])
        e = rows["exponent"].astype(np.int32)
        delta = ((x[:, 0].astype(np.int64) << e) + 128) >> 8
        mu8 = np.clip(center + delta, 0, 8 * 65535)
        level = np.clip(e * 4 + ((x[:, 1] + 256) >> 9), -16, 63)
        return np.column_stack([mu8, level]).astype("<i4")


def serialize(spectral, networks, counts):
    if type(spectral) is not bool:
        raise ValueError("spectral flag must be boolean")
    if len(networks) != 4:
        raise ValueError("need four networks")
    require(counts, (ROWS, SYMBOLS), 1, TOTAL)
    if not np.all(counts.sum(axis=1) == TOTAL):
        raise ValueError("bad table normalization")
    body = (
        SIGNATURE
        + struct.pack("<I", spectral)
        + b"".join(net.encode() for net in networks)
        + counts.astype("<u2").tobytes()
    )
    if len(body) != MODEL_BYTES - 4:
        raise ValueError("incorrect model length")
    return body + struct.pack("<I", zlib.crc32(body))


def parse(data: bytes):
    if len(data) != MODEL_BYTES or not data.startswith(SIGNATURE):
        raise ValueError("unexpected model layout")
    if struct.unpack("<I", data[-4:])[0] != zlib.crc32(data[:-4]):
        raise ValueError("model checksum mismatch")
    spectral = bool(struct.unpack_from("<I", data, 8)[0])
    pos = 12
    networks = []
    for _ in range(4):
        layers = []
        for m, n in LAYERS:
            w = np.frombuffer(data, dtype="i1", offset=pos, count=m * n).reshape(m, n)
            pos += m * n
            b = np.frombuffer(data, dtype="<i4", offset=pos, count=m)
            pos += m * 4
            layers.append((w, b))
        networks.append(Network(tuple(layers)))
    tables = np.frombuffer(data, dtype="<u2", offset=pos, count=ROWS * SYMBOLS).reshape(
        ROWS, SYMBOLS
    )
    if serialize(spectral, networks, tables) != data:
        raise ValueError("noncanonical model")
    return spectral, networks, tables

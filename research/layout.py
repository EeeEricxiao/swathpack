"""Byte layout for observations and portable integer models."""

from __future__ import annotations

import hashlib
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .ans import ROWS, SYMBOLS, TOTAL

WIDTH = 48
SIGNATURE = b"SWN1\r\n\x1a\n"
LAYERS = ((32, WIDTH), (16, 32), (2, 16))
ONE = 16384
OFFSETS = np.array([-7, -5, -4, -3, -2, -1, 1, 3, 5, 7])
TAPS = np.dtype([("code", "u1"), ("band", "u1"), ("value", "<u2"), ("neighbors", "<u2", (10,))])
RECORD = np.dtype(
    [("x", "i1", (WIDTH,)), ("base8", "<i4"), ("value", "<u2"), ("exponent", "u1"), ("band", "u1")]
)
BANK_BYTES = 64 * 10 * 2
NETWORK_BYTES = sum(out * (n + 4) for out, n in LAYERS)
MODEL_BYTES = 8 + BANK_BYTES + 4 * NETWORK_BYTES + 2 * ROWS * SYMBOLS + 4


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_records(path: Path, layout=RECORD):
    if path.stat().st_size == 0 or path.stat().st_size % layout.itemsize:
        raise ValueError("empty or incomplete observations")
    return np.memmap(path, mode="r", dtype=layout)


def available(code: int):
    if not 0 <= code < 64:
        raise ValueError("invalid filter code")
    return (-(code // 8) <= OFFSETS) & (code % 8 >= OFFSETS)


def require(array, shape, low, high):
    if (
        not isinstance(array, np.ndarray)
        or array.shape != shape
        or array.dtype.kind not in "iu"
        or int(array.min()) < low
        or int(array.max()) > high
    ):
        raise ValueError(f"expected integer array of shape {shape} in [{low}, {high}]")


def encode_bank(bank):
    require(bank, (64, 10), -32768, 32767)
    for code, row in enumerate(bank):
        if np.any(row[~available(code)] != 0) or row.sum() != (ONE if code else 0):
            raise ValueError("invalid filter support or sum")
    return bank.astype("<i2").tobytes()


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
        x = rows["x"].astype(np.int32)
        if x.ndim != 2 or x.shape[1] != WIDTH or np.any(x < -127):
            raise ValueError("invalid feature matrix")
        e = rows["exponent"].astype(np.int32)
        if np.any(e > 15) or np.any((rows["base8"] < 0) | (rows["base8"] > 8 * 65535)):
            raise ValueError("invalid context metadata")
        for (w, b), shift in zip(self.layers, (8, 7, 0), strict=True):
            x = x @ w.astype(np.int32).T + b.astype(np.int32)
            if shift:
                x = np.clip((x + (1 << (shift - 1))) >> shift, 0, 127)
        delta = ((x[:, 0].astype(np.int64) << e) + 128) >> 8
        mu8 = np.clip(rows["base8"] + delta, 0, 8 * 65535)
        level = np.clip(e * 4 + ((x[:, 1] + 256) >> 9), -16, 63)
        return np.column_stack([mu8, level]).astype("<i4")


def serialize(bank, networks, counts):
    if len(networks) != 4:
        raise ValueError("need four networks")
    require(counts, (ROWS, SYMBOLS), 1, TOTAL)
    if not np.all(counts.sum(axis=1) == TOTAL):
        raise ValueError("bad table normalization")
    body = (
        SIGNATURE
        + encode_bank(bank)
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
    bank = np.frombuffer(data, dtype="<i2", offset=8, count=640).reshape(64, 10)
    pos = 8 + BANK_BYTES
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
    if serialize(bank, networks, tables) != data:
        raise ValueError("noncanonical model")
    return bank, networks, tables

"""Rebuild the 18-byte grid inspector trace from entropy-decoder events."""

from __future__ import annotations

import argparse
import json
import struct

import numpy as np

from grid.research import images, lifting, model, records
from grid.research.reader import Reader
from grid.tools import examples

TRACE = np.dtype(
    [
        ("mu8", "<u4"),
        ("level", "i1"),
        ("expert", "u1"),
        ("mass", "<u2"),
        ("bits", "u1"),
        ("shift", "u1"),
        ("rank", "<u2"),
        ("med", "<u2"),
        ("raw", "<u2"),
        ("plane", "<u2"),
    ]
)
EXPECTED = records.ROOT / "grid/tests/web-trace.json"


def tile(data, decoder):
    history = []
    raw = decoder.tile(data, 64, 64, trace=history)
    if len(history) != 13 or TRACE.itemsize != 18:
        raise ValueError("expected a coded 13-band tile")
    side, _ = lifting.Side.read(data, (64, 64), decoder.spectral)
    out = np.zeros((64, 64, 13), dtype=TRACE)
    rank = 0
    for band, cells, values in history:
        n = len(values)
        trace = np.empty(n, dtype=TRACE)
        for j, key in enumerate(("mu8", "level", "mass", "bits", "med", "raw", "plane")):
            trace[key] = values[:, j]
        trace["rank"] = np.arange(rank, rank + n)
        trace["shift"] = side.shift
        trace["expert"] = model.EXPERT[band]
        out[:, :, band][np.ix_(cells.y, cells.x)] = trace.reshape(len(cells.y), len(cells.x))
        rank += n
    if np.count_nonzero(out["mass"]) != rank:
        raise ValueError("event index mismatch")
    return raw, {"events": rank, "sha256": records.sha(out.tobytes())}


def build():
    result = {}
    decoder = Reader(examples.MODEL.read_bytes())
    for key, site in examples.CHOICES.items():
        data = (examples.SAMPLES / f"{key}.swp").read_bytes()
        plain = decoder.unpack(data)
        examples.verify_source(plain, site)
        view = np.frombuffer(plain, "<u2", offset=len(examples.header())).reshape(256, 256, 13)
        base = 32 + 12 * 16 + len(examples.header())
        start = base
        for i in range(16):
            row, col = divmod(i, 4)
            end = base + struct.unpack_from("<I", data, 28 + 12 * i)[0]
            raw, record = tile(data[start:end], decoder)
            if raw != view[64 * row : 64 * row + 64, 64 * col : 64 * col + 64].tobytes():
                raise ValueError("tile order mismatch")
            result[f"{key}/{col}/{row}"] = record
            start = end
        if start != len(data):
            raise ValueError("trailing bytes")
    print(len(result), "tiles,", sum(x["events"] for x in result.values()), "grid events")
    return (json.dumps(result, sort_keys=True, indent=2) + "\n").encode("ascii")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    payload = build()
    if args.write:
        images.store(EXPECTED, payload)
    elif payload != EXPECTED.read_bytes():
        raise ValueError("grid inspector trace changed")


if __name__ == "__main__":
    main()

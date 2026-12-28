"""Trace one sample back to its rANS interval in a verified SWN2 archive."""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np

from grid.research import export, lifting, model
from grid.research.reader import MAX_BYTES, Reader
from research import ans


def locate(archive, x, y, band):
    """The caller has already checked every checksum, extent and sample."""
    w, h, prefix, suffix = struct.unpack_from("<4I", archive, 12)
    if not 0 <= x < w or not 0 <= y < h or not 0 <= band < 13:
        raise ValueError("pixel or channel outside this raster")
    cols, rows = (w + 63) // 64, (h + 63) // 64
    ox, oy = x - x % 64, y - y % 64
    tile = (y // 64) * cols + x // 64
    base = 32 + 12 * rows * cols + prefix + suffix

    def end(count):
        return base + (struct.unpack_from("<I", archive, 16 + 12 * count)[0] if count else 0)

    return {
        "x": x,
        "y": y,
        "band": band,
        "tile_index": tile,
        "tile_start": end(tile),
        "tile_stop": end(tile + 1),
        "origin": [ox, oy],
        "width": min(w - ox, 64),
        "height": min(h - oy, 64),
    }


def inspect(archive, x, y, band, weights):
    reader = Reader(weights)
    reader.unpack(archive)
    info = locate(archive, x, y, band)
    start = info["tile_start"]
    tile = archive[start : info["tile_stop"]]
    w, h = info["width"], info["height"]
    ox, oy = info["origin"]
    tx, ty = x - ox, y - oy
    if tile[0] == 0:
        offset = start + 1 + ((ty * w + tx) * 13 + band) * 2
        return {
            **info,
            "mode": "literal",
            "word_offset": offset,
            "value": struct.unpack_from("<H", archive, offset)[0],
        }

    history = []
    raw = reader.tile(tile, w, h, trace=history)
    side, payload = lifting.Side.read(tile, (h, w), reader.spectral)
    arr = np.frombuffer(raw, "<u2").reshape(h, w, 13)
    stack = ans.Reader(reader.table.tolist(), payload)
    offset = info["tile_stop"] - len(payload)
    rate = 0.0
    rank = 0
    hit = None
    for b, cells, events in history:
        expert = int(model.EXPERT[b])
        col = int(np.searchsorted(cells.x, tx, side="right")) - 1
        row = int(np.searchsorted(cells.y, ty, side="right")) - 1
        samples = cells.sample(arr, b).reshape(-1) >> side.shift
        for i, (detail, sample) in enumerate(zip(events, samples, strict=True)):
            mu8, level, mass, bits, med, raw_center, plane = map(int, detail)
            context = ans.context(expert, mu8, level)
            event = ans.event(context, int(sample))
            cdf = stack.tables[context.row]
            lower, upper = cdf[event.symbol : event.symbol + 2]
            state, pos = stack.state, stack.index
            decoded = stack.read(context)
            if decoded != sample or bits != event.k or mass != upper - lower:
                raise ValueError(f"scalar rANS mismatch at event {rank}")
            cost = math.log2(ans.TOTAL / mass) + bits
            rate += cost
            if b == band and i == row * len(cells.x) + col:
                anchor = [ox + int(cells.x[col]), oy + int(cells.y[row])]
                hit = {
                    "anchor": anchor,
                    "repeated": anchor != [x, y],
                    "footprint": [int(cells.dx[col]), int(cells.dy[row])],
                    "rank": rank,
                    "expert": expert,
                    "shift": side.shift,
                    "slopes_q5": side.weights[b].tolist(),
                    "guides": list(lifting.GUIDES[b]) if reader.spectral else [],
                    "med": med,
                    "raw": raw_center,
                    "plane": plane,
                    "mu8": mu8,
                    "level": level,
                    "prediction": mu8 * (1 << side.shift) / 8,
                    "value": decoded << side.shift,
                    "center": context.center,
                    "k": context.k,
                    "sign": context.sign,
                    "row": context.row,
                    "symbol": event.symbol,
                    "interval": [lower, upper],
                    "mass": mass,
                    "slot": state % ans.TOTAL,
                    "literal_bits": bits,
                    "literal": event.literal,
                    "state_before": state,
                    "state_after": stack.state,
                    "refill_start": offset + pos,
                    "refill_stop": offset + stack.index,
                    "refill_hex": payload[pos : stack.index].hex(),
                    "ideal_bits": cost,
                }
            rank += 1
    stack.finish()
    if hit is None or hit["value"] != arr[ty, tx, band]:
        raise ValueError("missing or inconsistent sample")
    return {
        **info,
        "mode": "coded",
        **hit,
        "events": rank,
        "side_bytes": offset - start,
        "initial_state_offset": offset,
        "entropy_bytes": len(payload),
        "tile_ideal_bits": rate,
        "tile_entropy_overhead_bits": len(payload) * 8 - rate,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    for key in ("x", "y", "band"):
        p.add_argument(key, type=int, help="zero-based index")
    p.add_argument("--model", type=Path, default=export.FILES["full-53"])
    a = p.parse_args()
    try:
        # Even 1 x 1 tiles cannot exceed 13 bytes of framing per 26 raw bytes.
        if a.archive.stat().st_size > MAX_BYTES * 3 // 2 + 32:
            raise ValueError("oversized input archive")
        if a.model.stat().st_size != model.MODEL_BYTES:
            raise ValueError("unexpected model size")
        result = inspect(a.archive.read_bytes(), a.x, a.y, a.band, a.model.read_bytes())
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()

"""Rebuild every Wasm inspector event and SWP1 tile with the NumPy specification."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

from research import ans, layout, reference

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/vectors"
TRACE = struct.Struct("<ibBHBxH")


def retained(a):
    # Each map describes a full row or a full column of the untrimmed tile.
    repeats = np.all(a[1:] == a[:-1], axis=(1, 2))
    mask = sum(1 << (int(i) + 1) for i in np.flatnonzero(repeats))
    return [0, *(np.flatnonzero(~repeats) + 1).tolist()], mask


def backwards(a):
    a = a.astype(np.int64)
    n = a.shape[-1]
    sites = np.arange(3, n - 3, 2)
    left, right = a[..., sites - 1], a[..., sites + 1]
    ll, rr = a[..., sites - 3], a[..., sites + 3]
    err = 20 * a[..., sites] - 12 * (left + right) + 2 * (ll + rr)
    shift = 3 * (left - right) - 2 * (ll - rr)
    return bool(np.abs(err + shift).sum() < np.abs(err - shift).sum())


def contexts(bands, bank, phase):
    h, w = bands.shape[1:]
    matrices = bands.tolist()
    for group, sequence in enumerate(reference.GROUPS):
        stride = 2 if group == 0 else 1
        for index, band in enumerate(sequence):
            refs = [matrices[b] for b in reference.REFS[band]]
            for y in range(0, h, stride):
                for x in range(0, w, stride):
                    yield (
                        group,
                        index,
                        y,
                        x,
                        band,
                        reference.raster(matrices[band], refs, x, y, stride),
                    )
            if group:
                continue
            for vertical in [False, True]:
                reverse = bool(phase & (1 << vertical))
                columns = bands.transpose(0, 2, 1) if vertical else bands[:, ::2, :]
                current = columns[band].tolist()
                others = [columns[j].tolist() for j in reference.REFS[band]]
                positions = range(1, columns.shape[2], 2)
                for p in reversed(positions) if reverse else positions:
                    for i, line in enumerate(current):
                        previous = current[i - 1] if i else None
                        result = reference.refine(
                            bank, line, previous, [q[i] for q in others], p, vertical, reverse
                        )
                        y, x = (p, i) if vertical else (i * 2, p)
                        yield (3, index, y, x, band, result)


def inspect(tile, decoder, nets):
    ys, rows = retained(tile)
    xs, cols = retained(tile.transpose(1, 0, 2))
    planes = tile[ys][:, xs].transpose(2, 0, 1)
    anchors = planes[list(reference.GROUPS[0])]
    phase = int(backwards(anchors)) + 2 * int(backwards(anchors.transpose(0, 2, 1)))
    obs = np.empty(planes.size, dtype=layout.RECORD)
    groups = np.empty(planes.size, dtype=np.uint8)
    positions = np.empty(planes.size, dtype=np.int64)
    width = tile.shape[1]
    for rank, event in zip(
        range(planes.size), contexts(planes, decoder.filters, phase), strict=True
    ):
        g, i, y, x, b, (base8, e, features) = event
        obs[rank] = (features + [96 * int(j == i) for j in range(6)], base8, planes[b, y, x], e, b)
        groups[rank] = g
        positions[rank] = (ys[y] * width + xs[x]) * 13 + b
    if len(np.unique(positions)) != planes.size:
        raise ValueError("ambiguous event locations")
    predictions = np.empty((planes.size, 2), dtype=np.int32)
    for g, net in enumerate(nets):
        use = groups == g
        predictions[use] = net.predict(obs[use])
    events = []
    output = bytearray(tile.size * TRACE.size)
    for rank, ((mu, level), group, pos, value) in enumerate(
        zip(
            predictions.tolist(),
            groups.tolist(),
            positions.tolist(),
            obs["value"].tolist(),
            strict=True,
        )
    ):
        e = ans.event(ans.context(group, mu, level), value)
        cdf = decoder.cdf[e.row]
        freq = cdf[e.symbol + 1] - cdf[e.symbol]
        TRACE.pack_into(output, pos * TRACE.size, mu, level, group, freq, e.k, rank)
        events.append(e)
    prefix = bytearray([0x80 | phase])
    for flag, mask in ((4, cols), (8, rows)):
        if mask:
            prefix[0] |= flag
            prefix += mask.to_bytes(8, "little")
    message = prefix + ans.pack(decoder.cdf, events)
    if len(message) > tile.nbytes:
        message = b"\0" + tile.astype("<u2", copy=False).tobytes()
    return message, output, events


def build():
    raw = reference.MODEL.read_bytes()
    decoder = reference.Decoder(raw)
    _, nets, _ = layout.parse(raw)
    result = {}
    total = 0
    examples = ROOT / "web/samples"
    meta = json.loads((examples / "manifest.json").read_bytes())
    for files in (FIXTURES.glob("*.swp"), (examples / f"{key}.swp" for key in meta)):
        for p in sorted(files):
            data = p.read_bytes()
            plain = decoder.unpack(data)
            _, _, w, h, head, tail = reference.HEADER.unpack_from(data)
            a = np.frombuffer(plain, "<u2", count=w * h * 13, offset=head).reshape(h, w, 13)
            n = ((w + 63) // 64) * ((h + 63) // 64)
            start = 32 + 12 * n + head + tail
            for i in range(n):
                row, col = divmod(i, (w + 63) // 64)
                tile = a[64 * row : 64 * row + 64, 64 * col : 64 * col + 64]
                message, traces, events = inspect(tile, decoder, nets)
                if data[start : start + len(message)] != message:
                    raise ValueError(f"tile bytes disagree for {p.name} at {i}")
                key = f"{p.stem}/{col}/{row}"
                if key in result:
                    raise ValueError("duplicate tile name")
                result[key] = {"events": len(events), "sha256": hashlib.sha256(traces).hexdigest()}
                if p.stem == "row":
                    print("First coded symbols", events[:3])
                total += len(events)
                start += len(message)
            if start != len(data):
                raise ValueError("tile lengths differ")
    print(len(result), "tiles,", total, "independently reconstructed events")
    return (json.dumps(result, indent=2, sort_keys=True) + "\n").encode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    path = FIXTURES / "trace.json"
    payload = build()
    if args.write:
        with path.open("xb") as f:
            f.write(payload)
    elif path.read_bytes() != payload:
        raise ValueError("trace digests differ")


if __name__ == "__main__":
    main()

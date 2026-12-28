"""Time 512-square rasters and four crop geometries, one scene per stratum."""

from __future__ import annotations

import argparse
import io
import json
import statistics
import subprocess
import tempfile
import zlib
from pathlib import Path

from . import export, images, panel, records

WINDOWS = ((144, 144, 32, 1), (176, 176, 32, 4), (128, 128, 128, 4), (160, 160, 128, 9))
FIELDS = (
    "index",
    "source_crc32",
    "packed_crc32",
    "bytes",
    "encode_ns",
    "open_ns",
    "full_ns",
    "pass",
    "window",
    "x",
    "y",
    "width",
    "tiles",
    "tile_bytes",
    "window_ns",
    "window_crc32",
)
DETAILS = ("id", "sha256", *FIELDS)
REPEATS = 5
SCENE_BYTES = 512 * 512 * 26
DIRECTORY = 32 + 12 * 64


def members(role):
    records.check_role(role)
    sites = panel.sites(role)
    quota = panel.PLANS[role][0]
    return sites[::quota]


def crc(data):
    return f"{zlib.crc32(data):08x}"


def prepare(root, role, target):
    import numpy as np
    import tifffile

    from transfer import bench, diagnose

    entries = images.sources(role)
    task = []
    for site in members(role):
        ref = entries[int(site["position"])]
        blob = images.checked(root / role, ref)
        pixels = diagnose.unpack(blob)
        check = tifffile.imread(io.BytesIO(blob), maxworkers=1)
        if not np.array_equal(pixels, check[bench.ORDER].transpose(1, 2, 0)):
            raise ValueError("reader disagreement on the full raster")
        raw = pixels.astype("<u2", copy=False).tobytes()
        path = target / f"site-{site['position']}.raw"
        path.write_bytes(raw)
        windows = [
            crc(pixels[y : y + w, x : x + w].astype("<u2", copy=False).tobytes())
            for x, y, w, _ in WINDOWS
        ]
        task.append((path, site["id"], records.sha(raw), crc(raw), windows))
    return task


def analyze(role, data):
    sites = members(role)
    rows = panel.decode(data, DETAILS)
    stride = REPEATS * len(WINDOWS)
    if len(rows) != len(sites) * stride:
        raise ValueError("wrong number of scenes or window calls")
    for i, site in enumerate(sites):
        block = rows[i * stride : (i + 1) * stride]
        common = block[0]
        for j, row in enumerate(block):
            epoch, offset = divmod(j, len(WINDOWS))
            k = (i + epoch + offset) % len(WINDOWS)
            x, y, width, tiles = WINDOWS[k]
            expected = (i, epoch, k, x, y, width, tiles)
            keys = ("index", "pass", "window", "x", "y", "width", "tiles")
            if (
                row["id"] != site["id"]
                or tuple(int(row[f]) for f in keys) != expected
                or any(row[f] != common[f] for f in DETAILS[:9])
                or not DIRECTORY < int(row["bytes"]) <= DIRECTORY + SCENE_BYTES + 64
                or not 0 < int(row["tile_bytes"]) < int(row["bytes"]) - DIRECTORY
                or any(int(row[f]) <= 0 for f in ("encode_ns", "open_ns", "full_ns", "window_ns"))
            ):
                raise ValueError(f"inconsistent scene at {i}/{j}")
        for k in range(len(WINDOWS)):
            visits = {(r["tile_bytes"], r["window_crc32"]) for r in block if int(r["window"]) == k}
            if len(visits) != 1:
                raise ValueError("repeated crop changed")
    full = rows[::stride]

    def med(table, field):
        return statistics.median(int(r[field]) for r in table)

    summary = {
        "scenes": len(full),
        "calls": len(rows),
        "packed_bytes": sum(int(r["bytes"]) for r in full),
        "raw_bytes": len(full) * SCENE_BYTES,
        "median_ns": {k: med(full, k + "_ns") for k in ("encode", "open", "full")},
        "windows": [],
    }
    for k, (x, y, width, tiles) in enumerate(WINDOWS):
        visits = [r for r in rows if int(r["window"]) == k]
        summary["windows"].append(
            {
                "x": x,
                "y": y,
                "width": width,
                "tiles": tiles,
                "median_ns": med(visits, "window_ns"),
                "touched_bytes": sum(int(v["tile_bytes"]) for v in visits[::REPEATS]),
            }
        )
    return summary


def measure(root, role, tool, output):
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)
        task = prepare(root, role, target)
        log = target / "visits.csv"
        subprocess.run(
            [tool.resolve(), export.FILES[records.LEAD], log, *(p for p, *_ in task)], check=True
        )
        samples = panel.decode(log.read_bytes(), FIELDS)
        for row in samples:
            _, name, digest, source, windows = task[int(row["index"])]
            if row["source_crc32"] != source or row["window_crc32"] != windows[int(row["window"])]:
                raise ValueError("independent raster or crop mismatch")
            row.update(id=name, sha256=digest)
    data = panel.encode(samples, DETAILS)
    summary = analyze(role, data)
    output.mkdir(exist_ok=True, parents=True)
    images.store(output / f"{role}-scenes.csv", data)
    print(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=["validation", "test"])
    p.add_argument("root", type=Path)
    p.add_argument("tool", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    measure(a.root, a.role, a.tool, a.output)


if __name__ == "__main__":
    main()

"""Post hoc input checks. Read the pinned Zstd TIFFs a second way."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import struct
from collections import Counter
from pathlib import Path

import numpy as np
import zstandard

from . import report, source

GROUPS = {
    "10m": [1, 2, 3, 7],
    "20m": [4, 5, 6, 10, 11, 12],
    "60m": [0, 8, 9],
    "joint": list(range(13)),
}
BANDS = [f"B{i:02d}" for i in range(1, 13)] + ["B8A"]
RECORDS = source.PANEL.parent


def unpack(blob):
    """Specific to these files. One independently compressed tile per plane."""
    if blob[:4] != b"II*\0":
        raise ValueError("wrong TIFF")
    ifd = struct.unpack_from("<I", blob, 4)[0]
    count = struct.unpack_from("<H", blob, ifd)[0]
    tags = {}
    for i in range(count):
        kind, typ, n = struct.unpack_from("<HHI", blob, ifd + 2 + 12 * i)
        field = ifd + 10 + 12 * i
        if typ not in (2, 3, 4):
            continue
        fmt = {2: "B", 3: "H", 4: "I"}[typ]
        start = field if struct.calcsize(fmt) * n <= 4 else struct.unpack_from("<I", blob, field)[0]
        tags[kind] = struct.unpack_from(f"<{n}{fmt}", blob, start)
    for tag, value in {
        256: 512,
        257: 512,
        259: 50000,
        277: 13,
        284: 2,
        317: 2,
        322: 512,
        323: 512,
    }.items():
        if tags.get(tag) != (value,):
            raise ValueError("requires the exact CloudSEN12 TIFF profile")
    if tags[258] != (16,) * 13 or tags[339] != (1,) * 13:
        raise ValueError("sample type mismatch")
    items = re.findall(rb'sample="(\d+)" role="description">(B[0-9A]{2})<', bytes(tags[42112]))
    names = {band.decode(): int(i) for i, band in items}
    if set(names) != set(BANDS) or set(names.values()) != set(range(13)):
        raise ValueError("unknown bands")
    data = np.empty((512, 512, 13), dtype="<u2")
    decoder = zstandard.ZstdDecompressor()
    for index, name in enumerate(BANDS):
        pos = names[name]
        start, size = tags[324][pos], tags[325][pos]
        raw = decoder.decompress(blob[start : start + size], max_output_size=512 * 512 * 2)
        values = np.frombuffer(raw, "<u2").reshape(512, 512)
        data[:, :, index] = np.cumsum(values, axis=1, dtype=np.uint16)
    return data


def audit_images(folder, bench_folder):
    records = (RECORDS / "transfer.csv").open("r", encoding="ascii", newline="")
    with (
        records,
        (bench_folder / "headers.bin").open("rb") as headers,
        (bench_folder / "pixels.raw").open("rb") as data,
    ):
        rows = csv.DictReader(records)
        for item in source.manifest(source.PANEL.read_bytes()):
            tensor = unpack(source.checked(folder, item))
            for t in range(36):
                y, x = 64 + 64 * (t // 6), 64 + 64 * (t % 6)
                raw = tensor[y : y + 64, x : x + 64].tobytes()
                chip = headers.read(report.HEADER) + raw
                row = next(rows)
                if (
                    item["position"] != row["patch"]
                    or str(t) != row["chip"]
                    or data.read(len(raw)) != raw
                    or source.digest(chip) != row["sha256"]
                ):
                    raise ValueError("chip differs from independent reconstruction")
        if next(rows, None) or headers.read(1) or data.read(1):
            raise ValueError("unexpected trailing data")


def describe(path, total):
    data = np.memmap(path, dtype="<u2", mode="r", shape=(total, 64, 64, 13))
    result = {}
    for name, bands in GROUPS.items():
        shapes = Counter()
        multiples = 0
        for i in range(0, total, 64):
            batch = data[i : i + 64][:, :, :, bands]
            w = 64 - np.all(batch[:, :, 1:] == batch[:, :, :-1], axis=(1, 3)).sum(1)
            h = 64 - np.all(batch[:, 1:] == batch[:, :-1], axis=(2, 3)).sum(1)
            shapes.update(zip(w.tolist(), h.tolist(), strict=True))
            multiples += int(np.count_nonzero(np.bitwise_or.reduce(batch, axis=(1, 2, 3)) & 3 == 0))
        retained = sum(w * h * n for (w, h), n in shapes.items())
        result[name] = {
            "files": total,
            "all_values_divisible_by_four": multiples,
            "removable_site_fraction": round(1 - retained / (total * 4096), 9),
            "compacted_shapes": {f"{w}x{h}": n for (w, h), n in sorted(shapes.items())},
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("validation", nargs="?", type=Path, help="optional EuroSAT validation directory")
    a = p.parse_args()
    audit_images(a.folder, a.work)
    result = {"cloudsen12": describe(a.work / "pixels.raw", 1800)}
    if a.validation:
        val = a.validation / "pixels.raw"
        spec = json.loads((RECORDS / "stream-validation.json").read_bytes())
        with val.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != spec["pixels_sha256"]:
                raise ValueError("wrong validation stream")
        result["eurosat_validation"] = describe(val, spec["count"])
    expected = json.loads((RECORDS / "diagnostic.json").read_bytes())
    if any(groups != expected[name] for name, groups in result.items()):
        raise ValueError("input diagnostic changed")
    print("Checked all 1800 chips with GDAL band names, Zstd and horizontal sums")
    for name, groups in result.items():
        print(name, {k: v["removable_site_fraction"] for k, v in groups.items()})


if __name__ == "__main__":
    main()

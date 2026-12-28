"""Post-hoc compatibility audit on both previously published panels.

Run swathgrid-bench with the grid model and an export folder for each
old panel. This audit decodes every exported archive with the second
reader and joins it to the original study by SHA-256, CRC32 and row.
"""

from __future__ import annotations

import argparse
import csv
import re
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from grid.research import images, panel, records

FIELDS = (
    "position",
    "sha256",
    "source_crc32",
    "eurosat_bytes",
    "grid_bytes",
    "grid_crc32",
    "grid_sha256",
)
PANELS = {"eurosat": (5139, 748), "transfer": (1800, 196)}
ORIGINAL = records.ROOT / "study"


def csv_rows(path):
    with path.open("r", encoding="ascii", newline="") as f:
        return list(csv.DictReader(f))


def reference(name):
    if name == "eurosat":
        meta = [r for r in csv_rows(ORIGINAL / "regions.csv") if r["role"] == "test"]
        sizes = csv_rows(ORIGINAL / "records/test.csv")
        for m, r in zip(meta, sizes, strict=True):
            if m["id"] != r["id"] or m["prefix"] != "748":
                raise ValueError("inconsistent EuroSAT index")
            yield m["sha256"], r["source_crc32"], int(r["full-37"])
    elif name == "transfer":
        for i, r in enumerate(csv_rows(ORIGINAL / "records/transfer.csv")):
            if divmod(i, 36) != (int(r["patch"]), int(r["chip"])):
                raise ValueError("inconsistent transfer index")
            yield r["sha256"], r["crc32"], int(r["full-37"])
    else:
        raise ValueError("unrecognized dataset")


def crc(data):
    return f"{zlib.crc32(data):08x}"


def decode(name, folder, workers):
    from grid.research.reader import Reader

    n, prefix = PANELS[name]
    base = folder / (name + "-posthoc")
    logs = records.rows(base.with_suffix(".csv"), records.BENCH, n)
    if sorted(p.name for p in base.iterdir()) != [f"{i:05d}.swp" for i in range(n)]:
        raise ValueError("incorrect export contents")
    reader = Reader(records.export.FILES[records.LEAD].read_bytes())
    expected = list(reference(name))
    model_id = records.model_ids()[records.LEAD]

    def check(i):
        row = logs[i]
        packed = (base / f"{i:05d}.swp").read_bytes()
        plain = reader.unpack(packed, prefix + records.SAMPLES * 2)
        sha, source_crc, old = expected[i]
        if (
            int(row["position"]) != i
            or row["source_crc32"] != source_crc
            or len(plain) != prefix + records.SAMPLES * 2
            or crc(plain) != source_crc
            or records.sha(plain) != sha
            or crc(packed) != row["packed_crc32"]
            or len(packed) != int(row["bytes"])
            or len(packed) != int(row["tile_bytes"]) + 44 + prefix
            or row["model_crc32"] != model_id
        ):
            raise ValueError(f"unmatched source or archive at {i}")
        return dict(
            zip(
                FIELDS,
                (i, sha, source_crc, old, len(packed), crc(packed), records.sha(packed)),
                strict=True,
            )
        )

    rows = [check(0)]
    with ThreadPoolExecutor(workers) as pool:
        for entry in pool.map(check, range(1, n)):
            rows.append(entry)
            if len(rows) % 500 == 0:
                print(name, len(rows), flush=True)
    return panel.encode(rows, FIELDS)


def analyze(name, data):
    n, prefix = PANELS[name]
    rows = panel.decode(data, FIELDS)
    if len(rows) != n:
        raise ValueError("invalid row count")
    result = dict(files=n, eurosat=0, grid=0, auto=0, grid_wins=0, ties=0)
    for i, (row, (sha, source_crc, old)) in enumerate(zip(rows, reference(name), strict=True)):
        new = int(row["grid_bytes"])
        if (
            int(row["position"]) != i
            or row["sha256"] != sha
            or row["source_crc32"] != source_crc
            or int(row["eurosat_bytes"]) != old
            or not prefix + 49 <= new <= prefix + 45 + records.SAMPLES * 2
            or not re.fullmatch("[0-9a-f]{8}", row["grid_crc32"])
            or not re.fullmatch("[0-9a-f]{64}", row["grid_sha256"])
        ):
            raise ValueError("invalid cross-profile record")
        result["eurosat"] += old
        result["grid"] += new
        result["auto"] += min(old, new)
        result["grid_wins"] += int(new < old)
        result["ties"] += int(new == old)
    return result


def run(name, folder=None, workers=4, write=False):
    path = images.RECORDS / f"revisit-{name}.csv"
    if not 1 <= workers <= 16 or (write and not folder):
        raise ValueError("need 1 to 16 workers and exports to write records")
    payload = decode(name, folder, workers) if folder else path.read_bytes()
    result = analyze(name, payload)
    if write:
        images.store(path, payload)
    elif payload != path.read_bytes():
        raise ValueError("post-hoc audit changed")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exports", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    for name in PANELS:
        print(name, run(name, args.exports, args.workers, args.write), flush=True)


if __name__ == "__main__":
    main()

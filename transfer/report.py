"""Audit the transfer measurements using the Python standard library."""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
from pathlib import Path

from . import source

SAMPLES = 64 * 64 * 13
HEADER = 196
NATIVE = ("full-37", "filters-37")
METHODS = (*NATIVE, "jpegxl-vertical-9", "trim-jxl", "lift-jxl", "ccsds-hybrid-3-early")
LEAD = METHODS[0]
COLUMNS = ["patch", "chip", "sha256", "crc32", *(x for k in METHODS for x in (k, k + "-crc32"))]


def read(data):
    rows = csv.DictReader(io.StringIO(data.decode("ascii")))
    if rows.fieldnames != COLUMNS:
        raise ValueError("unexpected columns")
    sums = [dict.fromkeys(METHODS, 0) for _ in range(50)]
    for n, row in zip(range(1800), rows, strict=True):
        i, j = divmod(n, 36)
        if (
            row["patch"] != str(i)
            or row["chip"] != str(j)
            or set(row) != set(COLUMNS)
            or None in row.values()
            or not re.fullmatch("[0-9a-f]{64}", row["sha256"])
            or any(not re.fullmatch("[0-9a-f]{8}", row[k]) for k in COLUMNS if k.endswith("crc32"))
        ):
            raise ValueError(f"invalid row {n}")
        for method in METHODS:
            size = int(row[method])
            if not HEADER < size < 4 * SAMPLES:
                raise ValueError("invalid byte count")
            sums[i][method] += size
    return sums


def saving(item, name):
    return 1 - item[LEAD] / item[name]


def summarize(patches):
    totals = {key: sum(p[key] for p in patches) for key in METHODS}
    return {
        "patches": len(patches),
        "bytes": totals,
        "saving": {k: round(saving(totals, k), 9) for k in METHODS[1:]},
    }


def summary(raw, listing):
    panel = source.manifest(listing)
    patches = read(raw)
    pooled = summarize(patches)
    details = {}
    for name in METHODS[1:]:
        gains = [saving(patch, name) for patch in patches]
        wins = sum(x > 0 for x in gains)
        ties = gains.count(0)
        details[name] = {
            "patches_smaller_equal_larger": [wins, ties, len(gains) - wins - ties],
            "worst_patch": gains.index(min(gains)),
            "best_patch": gains.index(max(gains)),
            "saving_range": [round(x, 9) for x in (min(gains), max(gains))],
        }

    def groups(column):
        return {
            value: summarize([p for p, r in zip(patches, panel, strict=True) if r[column] == value])
            for value in sorted({r[column] for r in panel})
        }

    return {
        "panel_sha256": source.digest(listing),
        "lengths_sha256": source.digest(raw),
        "files": 1800,
        "bytes_per_source": 2 * SAMPLES + HEADER,
        "bits_per_sample": {
            k: round(8 * v / (SAMPLES * 1800), 9) for k, v in pooled["bytes"].items()
        },
        "overall": pooled,
        "comparisons": details,
        "zone": groups("zone"),
        "clear_bin": groups("bin"),
        "patch_bytes": patches,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, default=source.PANEL.parent)
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    report = summary((args.records / "transfer.csv").read_bytes(), source.PANEL.read_bytes())
    expected = args.records / "transfer-summary.json"
    if args.save:
        with expected.open("x", encoding="ascii", newline="\n") as f:
            f.write(json.dumps(report, indent=2) + "\n")
    if json.loads(expected.read_bytes()) != report:
        raise ValueError("transfer summary differs")
    for name, bps in report["bits_per_sample"].items():
        print(
            name,
            bps,
            report["overall"]["saving"].get(name),
            report["comparisons"].get(name, {}).get("patches_smaller_equal_larger"),
        )


if __name__ == "__main__":
    main()

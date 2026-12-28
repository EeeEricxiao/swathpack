"""Recompute all SWP1 file-size comparisons from public, per-file lengths.

This module works offline with the files in the repository. No image
archive, deep learning framework, external codecs or GPU are needed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import layout

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "study"
RECORDS = STUDY / "records"
LEAD = "full-37"
STANDARD = "jpegxl-vertical-9"
PRIMARY = "lift-jxl"
MATCHED = ("trim-jxl", "lift-jxl")
OTHER_MODELS = (
    "full-83",
    "full-149",
    "uncalibrated-37",
    "location-37",
    "scale-37",
    "filters-37",
    "linear-37",
)
MODELS = {
    LEAD: ROOT / "models/eurosat-v1.swn",
    **{name: STUDY / "weights" / f"{name}.swn" for name in OTHER_MODELS},
}
SAMPLES = 64 * 64 * 13
HEADER = 748
BYTES = HEADER + SAMPLES * 2
BOOT = 20_000
SEED = 75109
REPEATS = 3
PANEL = 256


@dataclass(frozen=True)
class Chip:
    index: int
    cell: tuple[int, int]
    category: str


def membership(role):
    if role not in ("validation", "test"):
        raise ValueError("only validation and test are measured")
    lock = json.loads((STUDY / "split.json").read_bytes())
    raw = (STUDY / "regions.csv").read_bytes()
    if hashlib.sha256(raw).hexdigest() != lock["regions_sha256"]:
        raise ValueError("changed region table")
    chips = []
    for i, row in enumerate(csv.DictReader(io.StringIO(raw.decode("ascii")))):
        if i != int(row["id"]):
            raise ValueError("changed ID order")
        if row["role"] == role:
            if int(row["prefix"]) != HEADER:
                raise ValueError("unexpected prefix length")
            chips.append(
                Chip(i, (int(row["cell_x"]), int(row["cell_y"])), row["member"].split("/")[1])
            )
    if len(chips) != lock["counts"][role] or len({s.cell for s in chips}) != lock["cells"][role]:
        raise ValueError("wrong membership counts")
    return chips


def panel(chips):
    """An identically reproducible selection for timing and decoder checks."""

    def score(chip):
        return hashlib.sha256(f"SwathPack/speed/v1/{chip.index}".encode()).digest()

    return [chip.index for chip in sorted(chips, key=score)[:PANEL]]


def competitors():
    tune = json.loads((RECORDS / "tune.json").read_bytes())
    profiles = tune["profiles"]
    names = sorted({*tune["chosen"].values(), "ccsds-default"})
    for family, choice in tune["chosen"].items():
        best = min(
            (sum(tune["bytes"][key]), key)
            for key, info in profiles.items()
            if info["family"] == family
        )[1]
        if best != choice:
            raise ValueError("profile choice differs from tuning record")
    if len(names) != 9 or min(names, key=lambda k: sum(tune["bytes"][k])) != STANDARD:
        raise ValueError("different primary external codec")
    return names


def model_crcs():
    ids = {}
    for key, path in MODELS.items():
        mode, seed = key.split("-")
        record = json.loads((RECORDS / f"calibration-{seed}.json").read_bytes())
        expected = (
            record["uncalibrated_sha256"]
            if mode == "uncalibrated"
            else record["profiles"][mode]["sha256"]
        )
        if layout.sha(path) != expected:
            raise ValueError(f"wrong weights for {key}")
        raw = path.read_bytes()
        layout.parse(raw)
        ids[key] = f"{int.from_bytes(raw[-4:], 'little'):08x}"
    if len(set(ids.values())) != len(ids):
        raise ValueError("ambiguous profile identifiers")
    return ids


def fields(keys):
    return ["id", "source_crc32", *(label for name in keys for label in (name, name + "-crc32"))]


def crc(text):
    if re.fullmatch("[0-9a-f]{8}", text) is None:
        raise ValueError("malformed CRC")
    return text


def read_lengths(stream, chips, keys):
    rows = csv.reader(stream)
    if next(rows, []) != fields(keys):
        raise ValueError("unexpected fields in file-size table")
    values = np.empty((len(chips), len(keys)), dtype=np.int64)
    for i, (row, chip) in enumerate(zip(rows, chips, strict=True)):
        if len(row) != 2 + 2 * len(keys) or row[0] != str(chip.index):
            raise ValueError("missing or out-of-order measured chip")
        crc(row[1])
        for j, key in enumerate(keys):
            n = int(row[2 + 2 * j])
            if str(n) != row[2 + 2 * j] or not 1 <= n <= 8 * BYTES:
                raise ValueError("invalid file length")
            if key in MODELS and not HEADER + 44 + 5 <= n <= BYTES + 45:
                raise ValueError("invalid SWP1 envelope size")
            values[i, j] = n
            crc(row[3 + 2 * j])
    return values


def groups(labels):
    return {key: [i for i, k in enumerate(labels) if k == key] for key in sorted(set(labels))}


def clusters(values, memberships):
    return np.stack([values[rows].sum(0) for rows in memberships.values()])


def bootstrap(totals, *, seed=SEED, draws=BOOT):
    """Paired difference in total bytes relative to each competitor.

    Columns are methods. The first column is SwathPack. Rows are whole
    geographic cells. Use one common draw matrix for all competitors.
    """
    if totals.ndim != 2 or min(totals.shape) < 2 or np.any(totals <= 0):
        raise ValueError("need positive matched cell totals")
    k = totals.shape[0]
    idx = np.random.Generator(np.random.PCG64(seed)).integers(k, size=(draws, k), dtype=np.int64)
    samples = totals[idx].sum(1)
    gains = 1 - samples[:, :1] / samples[:, 1:]
    return np.quantile(gains, [0.025, 0.975], axis=0, method="linear").T


def rounded(x):
    return round(float(x), 9)


def summary(chips, values, keys):
    if values.shape != (len(chips), len(keys)) or keys[0] != LEAD:
        raise ValueError("unaligned score matrix")
    regions = groups([s.cell for s in chips])
    classes = groups([s.category for s in chips])
    area = clusters(values, regions)
    intervals = bootstrap(area)
    totals = values.sum(0)
    n = len(chips)
    lead = int(totals[0])
    methods = {}
    charged = lead + layout.MODEL_BYTES
    for j, key in enumerate(keys):
        total = int(totals[j])
        record = {
            "bytes": total,
            "bits_per_sample": rounded(8 * total / (n * SAMPLES)),
            "bytes_per_file": rounded(total / n),
        }
        if j:
            delta = values[:, j] - values[:, 0]
            ratios = 1 - values[:, 0] / values[:, j]
            d = area[:, j] - area[:, 0]
            record.update(
                {
                    "saving": rounded(1 - lead / total),
                    "cell_percentiles_95": list(map(rounded, intervals[j - 1])),
                    "equal_cell_mean": rounded(np.mean(d / area[:, j])),
                    "files_smaller_equal_larger": [
                        int((delta > 0).sum()),
                        int((delta == 0).sum()),
                        int((delta < 0).sum()),
                    ],
                    "cells_smaller_equal_larger": [
                        int((d > 0).sum()),
                        int((d == 0).sum()),
                        int((d < 0).sum()),
                    ],
                    "file_saving_quantiles": list(
                        map(rounded, np.quantile(ratios, [0, 0.05, 0.5, 0.95, 1], method="linear"))
                    ),
                    "worst_file_id": chips[int(np.argmin(ratios))].index,
                    "best_file_id": chips[int(np.argmax(ratios))].index,
                }
            )
        methods[key] = record
    baseline = int(totals[keys.index(STANDARD)])
    primary = int(totals[keys.index(PRIMARY)])

    def breakdown(members):
        result = {}
        for group, index in members.items():
            label = "/".join(map(str, group)) if isinstance(group, tuple) else group
            row = values[index].sum(0)
            result[label] = {
                "count": len(index),
                "bytes": dict(zip(keys, map(int, row), strict=True)),
            }
        return result

    return {
        "files": n,
        "regions": len(regions),
        "samples_per_file": SAMPLES,
        "original_bytes": n * BYTES,
        "model_bytes": layout.MODEL_BYTES,
        "lead_charged_once": charged,
        "saving_charged_once_vs_lift_jxl": rounded(1 - charged / (primary + layout.BANK_BYTES)),
        "lift_jxl_charged_once": primary + layout.BANK_BYTES,
        "mean_single_lift_jxl_with_bank": rounded(primary / n + layout.BANK_BYTES),
        "break_even_at_mean_sizes_vs_lift_jxl": math.ceil(
            (layout.MODEL_BYTES - layout.BANK_BYTES) * n / (primary - lead)
        )
        if primary > lead
        else None,
        "saving_charged_once_vs_jxl": rounded(1 - charged / baseline),
        "mean_single_file_with_model": rounded(lead / n + layout.MODEL_BYTES),
        "break_even_at_mean_sizes_vs_jxl": math.ceil(layout.MODEL_BYTES * n / (baseline - lead))
        if baseline > lead
        else None,
        "methods": methods,
        "cells": breakdown(regions),
        "categories": breakdown(classes),
    }


def score(role, folder=RECORDS):
    ids = model_crcs()
    keys = [*ids, *competitors(), *MATCHED]
    chips = membership(role)
    path = folder / f"{role}.csv"
    with path.open(encoding="ascii", newline="") as f:
        values = read_lengths(f, chips, keys)
    report = summary(chips, values, keys)
    return {
        "format": 1,
        "split": role,
        "primary": PRIMARY,
        "source_sha256": layout.sha(path),
        "bootstrap_draws": BOOT,
        "bootstrap_seed": SEED,
        "model_crc32": ids,
        **report,
    }


def speed(path, chips, lengths):
    expected = panel(chips)
    source = {int(row["id"]): row for row in lengths}
    times = []
    with path.open(encoding="ascii", newline="") as f:
        rows = csv.reader(f)
        if next(rows, []) != [
            "repeat",
            "id",
            "source_crc32",
            "packed_crc32",
            "bytes",
            "encode_ns",
            "decode_ns",
        ]:
            raise ValueError("unexpected timing fields")
        order = ((i + 1, k) for i in range(REPEATS) for k in expected)
        for (rep, k), (r, key, raw, encoded, size, en, de) in zip(order, rows, strict=True):
            ref = source[k]
            if (r, key, raw, encoded, size) != (
                str(rep),
                str(k),
                ref["source_crc32"],
                ref[LEAD + "-crc32"],
                ref[LEAD],
            ):
                raise ValueError("timing file and measured lengths do not match")
            if not 0 < min(int(en), int(de)) <= max(int(en), int(de)) < 10**12:
                raise ValueError("invalid elapsed time")
            times.append([int(en), int(de)])
    ns = np.array(times, dtype=np.int64)
    result = {
        "format": 1,
        "source_sha256": layout.sha(path),
        "repeats": REPEATS,
        "panel": len(expected),
        "measurements": len(times),
    }
    for name, v in zip(("encode", "decode"), ns.T, strict=True):
        med, q95 = np.quantile(v, [0.5, 0.95], method="linear")
        result[name] = {
            "median_ms": rounded(med / 1e6),
            "p95_ms": rounded(q95 / 1e6),
            "million_samples_per_second": rounded(SAMPLES * 1000 * len(v) / v.sum()),
            "MiB_per_second": rounded(BYTES * 1e9 * len(v) / v.sum() / 2**20),
            "pass_median_ms": [rounded(np.median(part) / 1e6) for part in np.split(v, REPEATS)],
        }
    return result


def timing(folder=RECORDS):
    with (folder / "test.csv").open(encoding="ascii", newline="") as f:
        lengths = list(csv.DictReader(f))
    return speed(folder / "timing.csv", membership("test"), lengths)


def check(key, report, save, folder=RECORDS):
    dest = folder / f"{key}-summary.json"
    result = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if save:
        with dest.open("x", encoding="ascii", newline="\n") as f:
            f.write(result)
    elif dest.read_bytes() != result.encode("ascii"):
        raise ValueError(f"{key} summary changed")
    print(key, report["source_sha256"])
    for name, line in report.get("methods", {}).items():
        print(f"{name:27} {line['bytes']:>12,d} {line['bits_per_sample']:.4f} bps")
    if key == "timing":
        print(report["encode"], report["decode"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, default=RECORDS, help="folder with the merged CSV files")
    p.add_argument("--only", choices=["validation", "test", "timing"])
    p.add_argument("--save", action="store_true", help="create missing summaries")
    a = p.parse_args()
    for key in [a.only] if a.only else ["validation", "test", "timing"]:
        check(
            key, timing(a.records) if key == "timing" else score(key, a.records), a.save, a.records
        )


if __name__ == "__main__":
    main()

"""Measure complete TIFF round trips with all selected JPEG XL profiles."""

from __future__ import annotations

import argparse
import csv
import hashlib
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

from . import controls, prepare, tune

LEGACY = "jxl-v1"
CODECS = (*controls.KINDS, LEGACY, controls.SELECT)
COLUMNS = [
    "position",
    "source_crc32",
    "selected",
    *(f"{k}_{field}" for k in CODECS for field in ("bytes", "crc32", "encode_ns", "decode_ns")),
]


@cache
def profiles():
    configured = tune.load()
    # The old transfer experiment used 16-bit vertical JPEG XL, effort 9.
    configured[LEGACY] = controls.Profile("plain", 9, "vertical", "fixed")
    return configured


def crc(b):
    return f"{zlib.crc32(b):08x}"


def measure(i, raw):
    start = {"position": i, "source_crc32": crc(raw)}
    payloads = {}
    search = 0
    selected = profiles()
    for k in CODECS:
        if k != controls.SELECT:
            profile = selected[k]
            t = time.perf_counter_ns()
            packed = profile.encode(raw)
            elapsed = time.perf_counter_ns() - t
            if k != LEGACY:
                search += elapsed
                payloads[k] = packed
            t = time.perf_counter_ns()
            restored = profile.decode(packed)
        else:
            t = time.perf_counter_ns()
            packed = controls.select(payloads)
            elapsed = search + time.perf_counter_ns() - t
            start["selected"] = controls.KINDS[packed[0]]
            t = time.perf_counter_ns()
            restored = controls.decode_selected(packed, selected)
        decode = time.perf_counter_ns() - t
        if restored != raw:
            raise ValueError(f"{k} mismatch at {i}")
        start.update(
            {
                f"{k}_bytes": len(packed),
                f"{k}_crc32": crc(packed),
                f"{k}_encode_ns": elapsed,
                f"{k}_decode_ns": decode,
            }
        )
    return start


def block(task):
    root, site, chips = task
    result = []
    with (root / "headers.bin").open("rb") as head, (root / "pixels.raw").open("rb") as src:
        head.seek(site * prepare.CHIPS * prepare.HEADER)
        src.seek(site * prepare.CHIPS * prepare.SAMPLES * 2)
        for j, chip in enumerate(chips):
            raw = head.read(prepare.HEADER) + src.read(prepare.SAMPLES * 2)
            if (
                int(chip["site"]) != site
                or int(chip["chip"]) != j
                or crc(raw) != chip["crc32"]
                or hashlib.sha256(raw).hexdigest() != chip["sha256"]
            ):
                raise ValueError("staged input mismatch")
            result.append(measure(site * prepare.CHIPS + j, raw))
    return result


def run(role, streams, path, workers):
    if not 1 <= workers <= 16:
        raise ValueError("choose 1 to 16 workers")
    root = streams / role
    rows = prepare.checked_chips(role, root)
    jobs = [
        (root, i // prepare.CHIPS, rows[i : i + prepare.CHIPS])
        for i in range(0, len(rows), prepare.CHIPS)
    ]
    print(role, {k: p.name for k, p in profiles().items()}, flush=True)
    totals = dict.fromkeys(CODECS, 0)
    with path.open("x", encoding="ascii", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS, lineterminator="\n")
        writer.writeheader()
        with ProcessPoolExecutor(workers) as pool:
            for i, batch in enumerate(pool.map(block, jobs), 1):
                writer.writerows(batch)
                for r in batch:
                    for name in CODECS:
                        totals[name] += r[f"{name}_bytes"]
                f.flush()
                if i % 5 == 0 or i == len(jobs):
                    print(i, "/", len(jobs), flush=True)
    print("verified", len(rows) * len(CODECS), "files")
    print(totals, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=["validation", "test"])
    p.add_argument("streams", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    run(a.role, a.streams, a.output, a.workers)


if __name__ == "__main__":
    main()

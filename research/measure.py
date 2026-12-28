"""Measure selected external profiles on complete TIFF files with byte checks."""

from __future__ import annotations

import argparse
import csv
import json
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from .boundary import ROOT
from .geography import PIXEL_BYTES
from .stage import load, selected
from .tune import SIZE, candidates, choose, panel, versions

TUNING = ROOT / "study" / "records" / "tune.json"


def settings(tune, lock, items):
    if (
        tune.get("format") != 1
        or tune["ids"] != panel(items)
        or set(tune["bytes"]) != set(candidates())
        or any(
            len(row) != SIZE or any(type(v) is not int or v <= 0 for v in row)
            for row in tune["bytes"].values()
        )
        or tune["regions_sha256"] != lock["regions_sha256"]
        or tune["profiles"] != {k: asdict(v) for k, v in candidates().items()}
        or tune["chosen"] != choose(tune["bytes"])
    ):
        raise ValueError("validation selection does not match this implementation")
    active = sorted({*tune["chosen"].values(), "ccsds-default"})
    return {name: candidates()[name] for name in active}


def measure_one(methods, item, data):
    item.check(data)
    fields = [item.index, f"{zlib.crc32(data):08x}"]
    for key, ctrl in methods.items():
        payload = ctrl.encode(data)
        recovered = ctrl.decode(payload)
        if recovered != data:
            raise ValueError(f"byte mismatch with {key} for image {item.index}")
        fields.extend((len(payload), f"{zlib.crc32(payload):08x}"))
    return fields


def collect(request):
    folder, methods, entries = request
    result = []
    with (folder / "headers.bin").open("rb") as meta, (folder / "pixels.raw").open("rb") as sample:
        for pos, item in entries:
            meta.seek(pos * item.prefix)
            sample.seek(pos * PIXEL_BYTES)
            data = meta.read(item.prefix) + sample.read(PIXEL_BYTES)
            result.append(measure_one(methods, item, data))
    return result


def fields(methods):
    return ["id", "source_crc32", *(label for name in methods for label in (name, name + "-crc32"))]


def run(root, dest, role, workers, *, matched=None):
    if dest.exists() or not 1 <= workers <= 16:
        raise ValueError("use a new file and one to sixteen workers")
    lock, items = load()
    spec = json.loads(TUNING.read_bytes())
    if versions() != spec["versions"]:
        raise ValueError("external control versions have changed")
    methods = settings(spec, lock, items)
    if matched is not None:
        if spec["chosen"]["jpegxl"] != "jpegxl-vertical-9":
            raise ValueError("hybrids no longer match JPEG XL selection")
        methods = matched
    entries = list(enumerate(selected(items, role)))
    folder = root / role
    if (
        {entry.prefix for _, entry in entries} != {748}
        or (folder / "headers.bin").stat().st_size != 748 * len(entries)
        or (folder / "pixels.raw").stat().st_size != PIXEL_BYTES * len(entries)
    ):
        raise ValueError("unexpected stream lengths")
    start = time.monotonic()
    tasks = [(folder, methods, entries[i : i + 16]) for i in range(0, len(entries), 16)]
    print(role, len(entries), list(methods), flush=True)
    result = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for group in pool.map(collect, tasks):
            result.extend(group)
            if len(result) % 512 == 0:
                print(
                    len(result), "/", len(entries), f"{time.monotonic() - start:.1f}s", flush=True
                )
    if [r[0] for r in result] != [item.index for _, item in entries]:
        raise ValueError("out of order")
    if role == "validation" and matched is None:
        trial = {i: j for j, i in enumerate(spec["ids"])}
        for row in result:
            if row[0] in trial:
                for j, key in enumerate(methods):
                    if row[2 + j * 2] != spec["bytes"][key][trial[row[0]]]:
                        raise ValueError("a validation length changed")
    with dest.open("x", encoding="ascii", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(fields(methods))
        writer.writerows(result)
    for j, name in enumerate(methods):
        print(name, sum(row[2 + 2 * j] for row in result))
    print(len(result) * len(methods), "exact file comparisons", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--role", choices=["validation", "test"], default="validation")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    run(a.root, a.dest, a.role, a.workers)


if __name__ == "__main__":
    main()

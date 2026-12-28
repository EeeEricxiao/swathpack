"""Select one JPEG XL configuration per family on two chips per validation site."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imagecodecs as ic
import numpy as np

from . import controls, images, prepare


def version():
    return {"numpy": np.__version__, "imagecodecs": ic.__version__, "jpegxl": ic.jpegxl_version()}


def positions():
    def key(i):
        return hashlib.sha256(f"SwathPack/grid/tune/v1/{i}".encode("ascii")).digest()

    result = []
    for i in range(45):
        start = i * prepare.CHIPS
        result.extend(sorted(range(start, start + prepare.CHIPS), key=key)[:2])
    return sorted(result)


def read(root, items, indices):
    with (root / "headers.bin").open("rb") as head, (root / "pixels.raw").open("rb") as src:
        for i in indices:
            head.seek(i * prepare.HEADER)
            src.seek(i * 2 * prepare.SAMPLES)
            raw = head.read(prepare.HEADER) + src.read(2 * prepare.SAMPLES)
            if hashlib.sha256(raw).hexdigest() != items[i]["sha256"]:
                raise ValueError("changed tuning file")
            yield i, raw


def score(pair):
    i, raw = pair
    sizes = {}
    times = {}
    for name, profile in controls.candidates().items():
        start = time.perf_counter_ns()
        packed = profile.encode(raw)
        split = time.perf_counter_ns()
        restored = profile.decode(packed)
        times[name] = [split - start, time.perf_counter_ns() - split]
        if restored != raw:
            raise ValueError(f"non-lossless profile {name} on chip {i}")
        sizes[name] = len(packed)
    return sizes, times


def winners(columns):
    profiles = controls.candidates()
    if set(columns) != set(profiles):
        raise ValueError("candidate names changed")
    n = len(positions())
    for sizes in columns.values():
        if len(sizes) != n or any(type(s) is not int or s < 200 for s in sizes):
            raise ValueError("incomplete search")
    return {
        kind: min(
            (name for name, p in profiles.items() if p.kind == kind),
            key=lambda name: (sum(columns[name]), name),
        )
        for kind in controls.KINDS
    }


def load(path=None, check_version=True):
    report = json.loads((path or images.RECORDS / "tune.json").read_bytes())
    if (
        report["positions"] != positions()
        or report["validation"] != prepare.digest(images.RECORDS / "validation-streams.json")
        or report["selected"] != winners(report["lengths"])
        or (check_version and report["versions"] != version())
    ):
        raise ValueError("control lock mismatch")
    profiles = controls.candidates()
    return {k: profiles[report["selected"][k]] for k in controls.KINDS}


def search(root, output, workers):
    if not 1 <= workers <= 16:
        raise ValueError("choose 1 to 16 workers")
    indices = positions()
    items = prepare.checked_chips("validation", root)
    lengths = {name: [] for name in controls.candidates()}
    timings = {name: [] for name in lengths}
    with ProcessPoolExecutor(workers) as pool:
        for i, (s, t) in enumerate(pool.map(score, read(root, items, indices)), 1):
            for name in lengths:
                lengths[name].append(s[name])
                timings[name].append(t[name])
            if i % 10 == 0:
                print(i, "/", len(indices), flush=True)
    report = {
        "versions": version(),
        "validation": prepare.digest(images.RECORDS / "validation-streams.json"),
        "positions": indices,
        "selected": winners(lengths),
        "lengths": lengths,
    }
    output.mkdir(exist_ok=True, parents=True)
    for name, table in [("tune", report), ("tune-times-ns", timings)]:
        with (output / f"{name}.json").open("xb") as f:
            f.write((json.dumps(table, separators=(",", ":")) + "\n").encode("ascii"))
    for item in load(output / "tune.json").values():
        print(item.name, sum(lengths[item.name]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("validation", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    search(args.validation, args.output, args.workers)


if __name__ == "__main__":
    main()

"""Run complete comparisons in a new working directory and verify published lengths."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

from . import export, images, panel, records, scenes, scores

TASKS = ("native", "external", "readers", "scenes", "merge")


def binary(folder, name):
    return (folder / (name + (".exe" if os.name == "nt" else ""))).resolve()


def compare(role, folder):
    for suffix in ("", "-joint-conformance", "-spatial-conformance"):
        for ext in [".csv", "-summary.json"] if not suffix else [".csv"]:
            name = role + suffix + ext
            expected = images.RECORDS / name
            actual = folder / name
            if expected.is_file() and actual.read_bytes() != expected.read_bytes():
                raise ValueError(f"measurement replication differs in {name}")
            if expected.is_file():
                print("matched", name, flush=True)


def check_scenes(role, folder):
    name = f"{role}-scenes.csv"
    blob = (folder / name).read_bytes()
    stats = scenes.analyze(role, blob)
    expected = images.RECORDS / name
    if expected.is_file():
        ref = panel.decode(expected.read_bytes(), scenes.DETAILS)
        for a, b in zip(panel.decode(blob, scenes.DETAILS), ref, strict=True):
            if any(a[k] != b[k] for k in scenes.DETAILS if not k.endswith("_ns")):
                raise ValueError("scene replication differs")
    print(role, stats["scenes"], "complete 512 x 512 images and", stats["calls"], "exact crops")


def run(role, actions, root, work, bin_dir, old, workers):
    from . import lock

    lock.verify()
    records.check_role(role)
    if not 1 <= workers <= 16:
        raise ValueError("expected one to sixteen workers")
    streams = root / "streams"
    work.mkdir(parents=True, exist_ok=True)
    output = work / "records"
    records.model_ids()
    if "native" in actions:
        from .prepare import checked_chips

        checked_chips(role, streams / role)
        for name, path in {**export.FILES, "eurosat-v1": records.OLD}.items():
            print(role, name, flush=True)
            tool = old.resolve() if name == "eurosat-v1" else binary(bin_dir, "swathgrid-bench")
            args = [tool, path, streams / role, str(workers), work / f"{role}-{name}.csv"]
            if name in records.READERS.values():
                args.append(work / f"{role}-{name}")
            subprocess.run(args, check=True)
    if "external" in actions:
        from . import external

        external.run(role, streams, work / f"{role}-external.csv", workers)
    if "readers" in actions:
        from . import conform

        for family, name in records.READERS.items():
            conform.run(
                export.FILES[name],
                role,
                streams,
                work / f"{role}-{name}",
                work / f"{role}-{family}-conformance.csv",
                min(4, workers),
            )
    if "scenes" in actions:
        scenes.measure(root, role, binary(bin_dir, "swathgrid-scenes"), output)
        check_scenes(role, output)
    if "merge" in actions:
        records.combine(role, streams, work, output)
        scores.verify(role, output, save=True)
        compare(role, output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=["validation", "test"])
    p.add_argument("root", type=Path, help="data root containing the source TIFFs and streams/")
    p.add_argument("work", type=Path, help="separate working directory for measurement outputs")
    p.add_argument("--bin-dir", type=Path, default=Path("grid/target/release"))
    p.add_argument("--old", type=Path, default=binary(Path("target/release"), "swath-bench"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--only", choices=TASKS, nargs="+", default=TASKS)
    a = p.parse_args()
    run(a.role, a.only, a.root, a.work, a.bin_dir, a.old, a.workers)


if __name__ == "__main__":
    main()

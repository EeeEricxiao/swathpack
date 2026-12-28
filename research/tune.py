"""Select controls on a fixed validation subset. Every candidate must round trip."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import imagecodecs
import numpy as np
import zstandard

from .controls import candidates
from .stage import load, read_stream, selected

SIZE = 256
# Source tree from joshuadarecullen/CCSDS-HSI-Compression at
# 813e52364a3f094a44bbf543c9365ba5dcdb4de2, checked against its archive.
CCSDS_TREE = "c0a09d6ba4defc0b372aad5831c544d7ee7e8057dda94b4df007ee822cf25005"


def source_digest(folder: Path):
    digest = hashlib.sha256()
    for name in sorted(
        f.relative_to(folder.parent).as_posix()
        for f in folder.rglob("*")
        if f.suffix in (".py", ".json") and f.is_file()
    ):
        data = (folder.parent / name).read_bytes().replace(b"\r\n", b"\n").rstrip()
        digest.update(name.encode() + b"\0" + hashlib.sha256(data).digest())
    return digest.hexdigest()


def panel(items):
    rows = selected(items, "validation")

    def score(p):
        return hashlib.sha256(f"SwathPack/dev/v1/{p.index}".encode()).digest()

    return sorted(row.index for row in sorted(rows, key=score)[:SIZE])


def versions():
    import ccsds
    import numba

    if source_digest(Path(ccsds.__file__).resolve().parent) != CCSDS_TREE:
        raise ValueError("wrong external CCSDS source files or tables")
    return {
        "numpy": np.__version__,
        "imagecodecs": imagecodecs.__version__,
        "jpegxl": imagecodecs.jpegxl_version(),
        "jpeg2k": imagecodecs.jpeg2k_version(),
        "lerc": imagecodecs.lerc_version(),
        "jpegls": imagecodecs.jpegls_version(),
        "zstandard": zstandard.__version__,
        "libzstd": list(zstandard.ZSTD_VERSION),
        "ccsds": ccsds.__version__,
        "numba": numba.__version__,
    }


def choose(sizes):
    choices = {}
    for key, ctrl in candidates().items():
        row = (sum(sizes[key]), key)
        if ctrl.family not in choices or row < choices[ctrl.family]:
            choices[ctrl.family] = row
    return {k: v[1] for k, v in sorted(choices.items())}


def run_chunk(group):
    lengths = {k: [] for k in candidates()}
    for key, method in candidates().items():
        for index, raw in group:
            packed = method.encode(raw)
            if method.decode(packed) != raw:
                raise ValueError(f"{key} changed validation file {index}")
            lengths[key].append(len(packed))
    return lengths


def records(root: Path):
    lock, items = load()
    selection = panel(items)
    keep = set(selection)
    records = [(p.index, data) for p, data in read_stream(root, "validation") if p.index in keep]
    if [i for i, _ in records] != selection or len(records) != SIZE:
        raise ValueError("missing validation image")
    return lock, records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="staged streams directory")
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if a.output.exists() or not 1 <= a.workers <= 16:
        raise ValueError("use a new output path and one to sixteen workers")
    start = time.monotonic()
    lock, rows = records(a.root)
    configs = candidates()
    sizes = {k: [] for k in configs}
    print("validation", len(rows), "profiles", len(configs), flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        tasks = [rows[i : i + 8] for i in range(0, len(rows), 8)]
        for idx, chunk in enumerate(pool.map(run_chunk, tasks)):
            for key, values in chunk.items():
                sizes[key].extend(values)
            print(f"{8 * (idx + 1)}/{SIZE} ({time.monotonic() - start:.1f}s)", flush=True)
    chosen = choose(sizes)
    for name in sorted(chosen.values(), key=lambda k: sum(sizes[k])):
        print(name, sum(sizes[name]), flush=True)
    result = {
        "format": 1,
        "regions_sha256": lock["regions_sha256"],
        "ids": [i for i, _ in rows],
        "versions": versions(),
        "profiles": {k: asdict(c) for k, c in configs.items()},
        "bytes": sizes,
        "chosen": chosen,
    }
    with a.output.open("x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

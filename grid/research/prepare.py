"""Stage 36 complete derived TIFFs per site, comparing two separate readers."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import tempfile
import zlib
from pathlib import Path

import numpy as np
import tifffile

from transfer import bench, diagnose, source

from . import images, panel

FIELDS = ("site", "chip", "sha256", "crc32")
HEADER = 196
SAMPLES = 13 * 64 * 64
SHAPE = (64, 64, 13)
CHIPS = 36


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def blocks(blob):
    """Compare band names vs positional order and two routes to recovering the pixels."""
    ref = diagnose.unpack(blob)
    raster = tifffile.imread(io.BytesIO(blob), maxworkers=1)
    if not np.array_equal(ref, raster[bench.ORDER].transpose(1, 2, 0)):
        raise ValueError("decoder or band order disagreement")
    for i, raw in zip(range(CHIPS), bench.blocks(raster), strict=True):
        y, x = (1 + i // 6) * 64, (1 + i % 6) * 64
        if len(raw) != SAMPLES * 2 or raw != ref[y : y + 64, x : x + 64].tobytes():
            raise ValueError(f"chip {i} differs from independent reconstruction")
        yield raw


def inventory(role, dest):
    files = {"pixels.raw": 2 * SAMPLES, "headers.bin": HEADER, "chips.csv": None}
    count = len(panel.sites(role)) * CHIPS
    inputs = {}
    for name, stride in files.items():
        path = dest / name
        if stride and path.stat().st_size != stride * count:
            raise ValueError(f"wrong length for {path}")
        inputs[name] = digest(path)
    meta = {
        "role": role,
        "sites": count // CHIPS,
        "chips": count,
        "sources_sha256": digest(images.RECORDS / f"{role}-sources.csv"),
        "header_bytes": HEADER,
        "samples": SAMPLES,
        "sha256": inputs,
    }
    return (json.dumps(meta, indent=2) + "\n").encode("ascii")


def checked_chips(role, dest):
    declared = (images.RECORDS / f"{role}-streams.json").read_bytes()
    if inventory(role, dest) != declared:
        raise ValueError(f"{role} inputs changed")
    return panel.decode((dest / "chips.csv").read_bytes(), FIELDS)


def pixels(role, dest):
    chips = checked_chips(role, dest)
    return np.memmap(dest / "pixels.raw", mode="r", dtype="<u2", shape=(len(chips), *SHAPE))


def stage(root, role, output, *, record=False):
    if role not in panel.PLANS:
        raise ValueError("unknown split")
    dest = output / role
    if dest.exists():
        raise FileExistsError(dest)
    output.mkdir(parents=True, exist_ok=True)
    ranges = images.sources(role)
    prefix = bench.prefix()
    chips = []
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        folder = Path(tmp)
        with (folder / "pixels.raw").open("xb") as px, (folder / "headers.bin").open("xb") as hd:
            for site, row in enumerate(ranges):
                for i, raw in enumerate(blocks(images.checked(root / role, row))):
                    complete = prefix + raw
                    chips.append(
                        dict(
                            site=site,
                            chip=i,
                            sha256=source.digest(complete),
                            crc32=f"{zlib.crc32(complete):08x}",
                        )
                    )
                    px.write(raw)
                    hd.write(prefix)
                if site % 25 == 24:
                    print(role, site + 1, "/", len(ranges), flush=True)
        (folder / "chips.csv").write_bytes(panel.encode(chips, FIELDS))
        data = inventory(role, folder)
        names = images.RECORDS / f"{role}-streams.json"
        if record:
            images.store(names, data)
        if data != names.read_bytes():
            raise ValueError(f"incorrect {role} stream hashes")
        dest.mkdir()
        for file in ("chips.csv", "headers.bin", "pixels.raw"):
            os.replace(folder / file, dest / file)
    print(role, len(chips), "exact comparisons,", len({c["sha256"] for c in chips}), "unique")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("roles", choices=list(panel.PLANS), nargs="+")
    p.add_argument("--record", action="store_true", help="initialize missing stream locks")
    a = p.parse_args()
    for role in a.roles:
        stage(a.root, role, a.output, record=a.record)


if __name__ == "__main__":
    main()

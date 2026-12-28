"""Recover the two 256-square demos or regenerate them from the validation stream.

No training data is needed for verification. All 32 recovered tiles must match
the published per-file SHA-256s after restoring their original 64-square headers.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import tifffile

from grid.research import images, panel, records
from grid.research.reader import Reader
from transfer.bench import prefix

CHOICES = {"ridges": 22, "stripes": 13}
SAMPLES = records.ROOT / "web/samples"
SIDE = 256
MODEL = records.ROOT / "grid/models/cloudsen12-v2.swn"


def header():
    """Keep the study's one-strip TIFF format, adjusting only its size."""
    result = bytearray(prefix())
    updates = {256: SIDE, 257: SIDE, 278: SIDE, 279: SIDE * SIDE * 26}
    for k in range(struct.unpack_from("<H", result, 58)[0]):
        pos = 60 + 12 * k
        tag = struct.unpack_from("<H", result, pos)[0]
        if tag in updates:
            struct.pack_into("<I", result, pos + 8, updates.pop(tag))
    if updates:
        raise ValueError("unexpected study header")
    return bytes(result)


def assemble(folder, site):
    a = np.memmap(folder / "pixels.raw", mode="r", dtype="<u2").reshape(-1, 6, 6, 64, 64, 13)
    center = a[site, 1:5, 1:5].transpose(0, 2, 1, 3, 4)
    return header() + center.tobytes()


def verify_source(plain, site):
    if len(plain) != len(header()) + SIDE**2 * 26 or not plain.startswith(header()):
        raise ValueError("unexpected example TIFF")
    a = tifffile.imread(io.BytesIO(plain), maxworkers=1)
    if a.shape != (SIDE, SIDE, 13) or a.dtype != np.uint16:
        raise ValueError("unexpected example shape")
    if a.astype("<u2", copy=False).tobytes() != plain[len(header()) :]:
        raise ValueError("interleaved bytes changed")
    with (images.RECORDS / "validation.csv").open("r", encoding="ascii", newline="") as f:
        rows = list(csv.DictReader(f))
    for y in range(4):
        for x in range(4):
            chip = (y + 1) * 6 + x + 1
            rec = rows[36 * site + chip]
            patch = a[64 * y : 64 * y + 64, 64 * x : 64 * x + 64]
            if (int(rec["site"]), int(rec["chip"])) != (site, chip) or records.sha(
                prefix() + patch.astype("<u2", copy=False).tobytes()
            ) != rec["sha256"]:
                raise ValueError(f"validation tile {site}/{chip} changed")


def encode(cli, plain):
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "source.tif"
        dest = source.with_suffix(".swp")
        source.write_bytes(plain)
        subprocess.run([cli, "--profile", "auto", "pack", source, dest], check=True)
        return dest.read_bytes()


def examples(cli=None, streams=None, write=False):
    if write and (cli is None or streams is None):
        raise ValueError("writing examples requires both the CLI and validation stream")
    decoder = Reader(MODEL.read_bytes())
    meta = {}
    for k, site in CHOICES.items():
        row = panel.sites("validation")[site]
        name = f"{k}.swp"
        path = SAMPLES / name
        if streams is None:
            packed = path.read_bytes()
            plain = decoder.unpack(packed)
            if cli and encode(cli, plain) != packed:
                raise ValueError("auto profile changed")
        else:
            plain = assemble(streams, site)
            packed = encode(cli, plain) if cli else path.read_bytes()
            if decoder.unpack(packed) != plain:
                raise ValueError("sample does not recover validation pixels")
        verify_source(plain, site)
        if write:
            images.store(path, packed)
        elif path.read_bytes() != packed:
            raise ValueError("unexpected packed bytes")
        meta[k] = {
            "name": f"{k}.tif",
            "position": site,
            "source": row["id"],
            "window_xywh": [128, 128, SIDE, SIDE],
            "bytes": len(packed),
            "packed_sha256": records.sha(packed),
            "original_sha256": records.sha(plain),
        }
        print(k, row["id"], len(packed), records.sha(plain))
    report = (json.dumps(meta, indent=2) + "\n").encode("ascii")
    if write:
        images.store(SAMPLES / "grid.json", report)
    elif (SAMPLES / "grid.json").read_bytes() != report:
        raise ValueError("manifest mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--streams", type=Path, help="path to streams/validation")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    examples(args.cli.resolve() if args.cli else None, args.streams, args.write)


if __name__ == "__main__":
    main()

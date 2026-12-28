"""Create a stable spatial manifest from a locally verified input archive."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

from .assets import ARCHIVE, verify
from .geography import PIXEL_BYTES, assign, audit, inspect

ROOT = Path(__file__).resolve().parents[1]
MEMBERS = ROOT / "study" / "regions.csv"
LOCK = ROOT / "study" / "split.json"
FIELDS = ("id", "member", "cell_x", "cell_y", "role", "prefix", "sha256", "pixels_sha256")
COUNT = 27000


def entries(file):
    names = [p for p in file.infolist() if not p.is_dir()]
    if len(names) != COUNT or len({p.filename for p in names}) != COUNT:
        raise ValueError("unexpected archive inventory")
    for item in sorted(names, key=lambda p: p.filename):
        parts = item.filename.split("/")
        if (
            len(parts) != 3
            or parts[0] != "EuroSAT_MS"
            or not parts[1].isalpha()
            or not parts[2].isascii()
            or not parts[2].endswith(".tif")
            or not parts[2].startswith(parts[1] + "_")
            or not parts[2][len(parts[1]) + 1 : -4].isdigit()
            or not PIXEL_BYTES + 8 <= item.file_size <= PIXEL_BYTES + 65535
        ):
            raise ValueError(f"unexpected archive entry {item.filename!r}")
        yield item


def compile_split(path):
    digest = verify(path)
    rows = []
    with zipfile.ZipFile(path) as file:
        for entry in entries(file):
            rows.append(inspect(entry.filename, file.read(entry)))
            if len(rows) % 3000 == 0:
                print(len(rows), "headers checked", flush=True)
    labels = assign(rows)
    report = audit(rows, labels)
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(FIELDS)
    for i, (row, tag) in enumerate(zip(rows, labels, strict=True)):
        writer.writerow([i, row.path, *row.region, tag, row.prefix, row.sha256, row.pixel_sha256])
    data = buf.getvalue().encode("ascii")
    info = {
        "format": 1,
        "archive_sha256": digest,
        "regions_sha256": hashlib.sha256(data).hexdigest(),
        **report,
    }
    return data, (json.dumps(info, indent=2, allow_nan=False) + "\n").encode("ascii")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument(
        "--output", type=Path, help="New output directory. Omit to verify the published split."
    )
    args = p.parse_args()
    members, lock = compile_split(args.archive)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / MEMBERS.name).write_bytes(members)
        (args.output / LOCK.name).write_bytes(lock)
    elif MEMBERS.read_bytes() != members or LOCK.read_bytes() != lock:
        raise ValueError("split differs from published manifest")
    print(lock.decode("ascii"))


if __name__ == "__main__":
    main()

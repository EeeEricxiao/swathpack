"""Build local training and validation streams in manifest order, without TIFF decoding."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .assets import ARCHIVE, verify
from .boundary import COUNT, FIELDS, LOCK, MEMBERS
from .geography import PILOTS, PIXEL_BYTES, ROLES, bucket
from .layout import sha


@dataclass(frozen=True)
class Item:
    index: int
    member: str
    cell: tuple[int, int]
    role: str
    prefix: int
    digest: str
    pixels: str

    def check(self, data: bytes):
        pixels = memoryview(data)[self.prefix :]
        if (
            len(pixels) != PIXEL_BYTES
            or hashlib.sha256(data).hexdigest() != self.digest
            or hashlib.sha256(pixels).hexdigest() != self.pixels
        ):
            raise ValueError(f"wrong original bytes at chip {self.index}")
        return pixels


def manifest(raw: bytes, lock: dict):
    if lock.get("format") != 1 or hashlib.sha256(raw).hexdigest() != lock.get("regions_sha256"):
        raise ValueError("unrecognized membership list")
    reader = csv.reader(io.StringIO(raw.decode("ascii")))
    if tuple(next(reader)) != FIELDS:
        raise ValueError("wrong manifest fields")
    seen = set()
    pixels = set()
    items = []
    for i, (j, path, ix, iy, role, start, digest, px) in enumerate(reader):
        pair = (int(ix), int(iy))
        if i != int(j) or path in seen or not 8 <= int(start) <= 65535:
            raise ValueError("invalid chip index or header size")
        seen.add(path)
        if role in ROLES:
            if bucket(*pair) != role or px in pixels or path.split("/")[-1] in PILOTS:
                raise ValueError("split membership violation")
            pixels.add(px)
        items.append(Item(i, path, pair, role, int(start), digest, px))
    if len(items) != COUNT or lock["counts"] != dict(Counter(p.role for p in items)):
        raise ValueError("wrong partition sizes")
    return items


def load():
    lock = json.loads(LOCK.read_bytes())
    return lock, manifest(MEMBERS.read_bytes(), lock)


def selected(items, role):
    chosen = [p for p in items if p.role == role]
    if role not in ROLES or not chosen:
        raise ValueError("unknown or empty split")
    return chosen


def stage(file: zipfile.ZipFile, items: list[Item], role: str, dest: Path, lock: dict):
    subset = selected(items, role)
    folder = dest / role
    folder.mkdir(parents=True, exist_ok=False)
    raw = folder / "pixels.raw"
    metadata = folder / "headers.bin"
    with raw.open("xb") as pixel_stream, metadata.open("xb") as headers:
        for item in subset:
            entry = file.getinfo(item.member)
            if entry.file_size != item.prefix + PIXEL_BYTES:
                raise ValueError("size mismatch in ZIP member")
            data = file.read(entry)
            pixels = item.check(data)
            pixel_stream.write(pixels)
            headers.write(data[: item.prefix])
    result = {
        "role": role,
        "count": len(subset),
        "regions_sha256": lock["regions_sha256"],
        "headers_sha256": sha(metadata),
        "pixels_sha256": sha(raw),
    }
    (folder / "stream.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="ascii", newline="\n"
    )
    return result


def read_stream(root: Path, role: str):
    """Read back both streams and check against the committed per-image hashes."""
    lock, items = load()
    folder = root / role
    subset = selected(items, role)
    raw = folder / "pixels.raw"
    metadata = folder / "headers.bin"
    report = json.loads((folder / "stream.json").read_bytes())
    if (
        report["role"] != role
        or report["count"] != len(subset)
        or report["regions_sha256"] != lock["regions_sha256"]
        or raw.stat().st_size != len(subset) * PIXEL_BYTES
        or metadata.stat().st_size != sum(x.prefix for x in subset)
    ):
        raise ValueError("incorrect stream metadata")
    with raw.open("rb") as pixel_stream, metadata.open("rb") as headers:
        for item in subset:
            data = headers.read(item.prefix) + pixel_stream.read(PIXEL_BYTES)
            item.check(data)
            yield item, data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    args = p.parse_args()
    lock, items = load()
    if verify(args.archive) != lock["archive_sha256"]:
        raise ValueError("unsupported archive")
    with zipfile.ZipFile(args.archive) as file:
        for role in ("train", "validation"):
            print(json.dumps(stage(file, items, role, args.dest, lock)), flush=True)


if __name__ == "__main__":
    main()

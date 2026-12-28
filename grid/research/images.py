"""Download pinned Sentinel-2 TIFF ranges or rediscover them from the source records."""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from transfer import source

from . import panel

FIELDS = ("position", "id", "start", "size", "sha256")
RECORDS = panel.STUDY / "records"


def store(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"conflicting data at {path}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as t:
        t.write(data)
    try:
        if path.exists():
            if path.read_bytes() != data:
                raise ValueError(f"conflicting data at {path}")
        else:
            os.replace(t.name, path)
    finally:
        Path(t.name).unlink(missing_ok=True)


def validate(site, row):
    lo, n = int(site["record_start"]), int(site["record_bytes"])
    start, size = int(row["start"]), int(row["size"])
    if (
        site["position"] != row["position"]
        or site["id"] != row["id"]
        or not 200 <= start - lo <= n - size
        or not 8 <= size <= 4 * 2**20
        or not re.fullmatch("[0-9a-f]{64}", row["sha256"])
    ):
        raise ValueError(f"invalid subordinate range for {site['id']}")


def sources(role, payload=None):
    if payload is None:
        payload = (RECORDS / f"{role}-sources.csv").read_bytes()
    rows = panel.decode(payload, FIELDS)
    for site, row in zip(panel.sites(role), rows, strict=True):
        validate(site, row)
    return rows


def path(folder, row):
    return folder / f"image-{int(row['position']):03d}.tif"


def checked(folder, row, *, download=False):
    dest = path(folder, row)
    if download and not dest.exists():
        data = source.chunk(int(row["start"]), int(row["size"]))
    else:
        data = dest.read_bytes()
    if (
        len(data) != int(row["size"])
        or source.digest(data) != row["sha256"]
        or data[:4] != b"II*\0"
    ):
        raise ValueError(f"wrong source for {row['id']}")
    if download:
        store(dest, data)
    return data


def derive(folder, site, *, resume=False):
    dest = path(folder, site)
    receipt = dest.with_suffix(".json")
    if resume and receipt.exists():
        row = json.loads(receipt.read_bytes())
        if set(row) != set(FIELDS):
            raise ValueError("invalid cached receipt")
        validate(site, row)
        checked(folder, row)
        return row
    start = int(site["record_start"])
    record = source.chunk(start, int(site["record_bytes"]))
    offset, data = source.image_range(record)
    row = dict(
        position=site["position"],
        id=site["id"],
        start=str(start + offset),
        size=str(len(data)),
        sha256=source.digest(data),
    )
    validate(site, row)
    store(dest, data)
    store(receipt, (json.dumps(row, sort_keys=True) + "\n").encode("ascii"))
    return row


def process(root, role, action, resume=False, workers=3):
    if role not in panel.PLANS or action not in {"download", "verify", "derive"}:
        raise ValueError("unknown request")
    if not 1 <= workers <= 4:
        raise ValueError("expected one to four workers")
    if role == "test":
        if not (panel.STUDY / "freeze.json").is_file():
            raise ValueError("freeze the protocol before opening test images")
        from . import lock

        lock.verify()
    folder = root / role
    if action != "verify":
        folder.mkdir(parents=True, exist_ok=True)
    name = f"{role}-sources.csv"
    planned = panel.sites(role) if action == "derive" else sources(role)

    def fetch(item):
        if action == "derive":
            return derive(folder, item, resume=resume)
        checked(folder, item, download=action == "download")
        return item

    received = []
    with ThreadPoolExecutor(workers) as pool:
        for i, item in enumerate(pool.map(fetch, planned), 1):
            received.append(item)
            if i % 12 == 0 or i == len(planned):
                print(role, i, "/", len(planned), flush=True)
    payload = panel.encode(received, FIELDS)
    sources(role, payload)
    manifest = RECORDS / name
    if manifest.exists() and payload != manifest.read_bytes():
        raise ValueError("derived ranges differ from published manifest")
    if action == "derive":
        store(root / name, payload)
    print(name, source.digest(payload), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["download", "verify", "derive"])
    p.add_argument("root", type=Path, help="data directory outside the source tree")
    p.add_argument("roles", nargs="+", choices=list(panel.PLANS))
    p.add_argument("--resume", action="store_true", help="reuse verified local discovery receipts")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    for role in a.roles:
        process(a.root, role, a.action, a.resume, a.workers)


if __name__ == "__main__":
    main()

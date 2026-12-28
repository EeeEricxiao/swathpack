"""Read a small, deterministic CloudSEN12 panel with bounded HTTP range requests."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import re
import struct
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

PART = "https://huggingface.co/datasets/tacofoundation/cloudsen12/resolve/f9490f7de11b4f387f72ef800e73ccbb754711de/cloudsen12-l1c.0000.part.taco"
PART_BYTES = 19_999_240_917
INDEX_START = 19_998_414_207
INDEX_BYTES = 813_515
INDEX_SHA = "de4a52ca482ca3e681a0f890545187a7af61c9b5ed8e23993c513980d7f2b8e8"
ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "study/records/cloudsen12.csv"
ZONES = ("AF", "AS", "NA", "OC", "SA")
COLUMNS = ("position", "id", "zone", "clear", "bin", "start", "size", "sha256")


def digest(b):
    return hashlib.sha256(b).hexdigest()


def chunk(start, size):
    """Stop at the response headers if an intermediary ignores the range."""
    if not 0 < size <= 4 * 2**20 or not 0 <= start <= PART_BYTES - size:
        raise ValueError("request exceeds bounds")
    span = f"{start}-{start + size - 1}"
    headers = {"Range": "bytes=" + span, "Accept-Encoding": "identity"}
    for attempt in range(4):
        try:
            with urlopen(Request(PART, headers=headers), timeout=75) as response:
                if (
                    response.status != 206
                    or response.headers.get("Content-Range") != f"bytes {span}/{PART_BYTES}"
                ):
                    raise ValueError("missing or unexpected range")
                data = response.read(size + 1)
                if len(data) != size:
                    raise OSError("incomplete range")
                return data
        except (OSError, URLError) as e:
            if attempt == 3 or (
                isinstance(e, HTTPError) and e.code not in (408, 429, 500, 502, 503, 504)
            ):
                raise
            time.sleep(2**attempt)
    raise RuntimeError("unreachable")


def parquet(payload):
    import duckdb

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "dir.parquet"
        path.write_bytes(payload)
        with duckdb.connect(config={"threads": 1}) as con:
            table = con.read_parquet(str(path))
            return [dict(zip(table.columns, row, strict=True)) for row in table.fetchall()]


def seeded(row):
    key = row["tortilla:id"]
    return digest(f"SwathPack/transfer/v1/{key}".encode()), key


def select(rows):
    groups = {(zone, b): [] for zone in ZONES for b in range(5)}
    for row in rows:
        pct = row["clear_percentage"]
        zone = row["equi_zone"]
        if (
            row["label_type"] == "high"
            and row["stac:time_start"] >= 1546300800
            and row["stac:raster_shape"] == [512, 512]
            and zone in ZONES
            and pct is not None
            and 0 <= pct <= 100
        ):
            groups[zone, min(pct // 20, 4)].append(row)
    seen = set()
    selected = []
    for key, group in groups.items():
        count = 0
        for row in sorted(group, key=seeded):
            roi = row["roi_id"]
            if roi in seen:
                continue
            seen.add(roi)
            if not row["tortilla:id"].startswith(roi + "__"):
                raise ValueError("patch identifier changed")
            selected.append(row)
            count += 1
            if count == 2:
                break
        else:
            raise ValueError(f"not enough distinct locations for {key}")
    return selected


def image_range(record):
    if record[:2] != b"#y":
        raise ValueError("unexpected container")
    start, length = struct.unpack_from("<QQ", record, 2)
    if start + length != len(record) or not 0 < length < 65536:
        raise ValueError("unexpected inner directory")
    matches = [r for r in parquet(record[start:]) if r["tortilla:id"] == "s2l1c"]
    if len(matches) != 1 or matches[0]["tortilla:file_format"] != "GTiff":
        raise ValueError("missing original spectrum")
    image = matches[0]
    pos, n = image["tortilla:offset"], image["tortilla:length"]
    if pos < 200 or n < 8 or pos + n > start or record[pos : pos + 4] != b"II*\x00":
        raise ValueError("bad image extent")
    return pos, record[pos : pos + n]


def put(folder, pos, data):
    dest = folder / f"image-{pos:02d}.tif"
    if dest.exists():
        if dest.read_bytes() != data:
            raise ValueError(f"conflicting source {dest}")
        return
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
        tmp.write(data)
    Path(tmp.name).replace(dest)


def derive(folder, index):
    if digest(index) != INDEX_SHA:
        raise ValueError("wrong index")
    panel = select(parquet(index))

    def read(pair):
        pos, row = pair
        start = row["tortilla:offset"]
        record = chunk(start, row["tortilla:length"])
        offset, data = image_range(record)
        pct = row["clear_percentage"]
        put(folder, pos, data)
        return [
            pos,
            row["tortilla:id"],
            row["equi_zone"],
            pct,
            min(4, pct // 20),
            start + offset,
            len(data),
            digest(data),
        ]

    # Only the image bytes are saved. Other members, including masks, are ignored.
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(COLUMNS)
    with ThreadPoolExecutor(3) as pool:
        for values in pool.map(read, enumerate(panel)):
            print(*values[:5], flush=True)
            writer.writerow(values)
    return stream.getvalue().encode("ascii")


def manifest(payload):
    reader = csv.DictReader(io.StringIO(payload.decode("ascii")))
    if reader.fieldnames != list(COLUMNS):
        raise ValueError("unexpected columns")
    result = list(reader)
    seen = set()
    for i, r in zip(range(50), result, strict=True):
        roi = (r["id"] or "").split("__")[0]
        if (
            set(r) != set(COLUMNS)
            or None in r.values()
            or int(r["position"]) != i
            or r["zone"] != ZONES[i // 10]
            or int(r["bin"]) != i // 2 % 5
            or not 0 <= int(r["clear"]) <= 100
            or min(4, int(r["clear"]) // 20) != int(r["bin"])
            or not re.fullmatch(r"ROI_\d{5}__\d{8}T\d{6}_\d{8}T\d{6}_T[A-Z0-9]{5}", r["id"])
            or roi in seen
            or not 200 <= int(r["start"]) <= INDEX_START - int(r["size"])
            or not 8 <= int(r["size"]) <= 4 * 2**20
            or not re.fullmatch(r"[0-9a-f]{64}", r["sha256"])
        ):
            raise ValueError(f"invalid panel row {i}")
        seen.add(roi)
    return result


def checked(folder, row, download=False):
    pos = int(row["position"])
    path = folder / f"image-{pos:02d}.tif"
    if download and not path.exists():
        data = chunk(int(row["start"]), int(row["size"]))
    else:
        data = path.read_bytes()
    if len(data) != int(row["size"]) or digest(data) != row["sha256"]:
        raise ValueError(f"source mismatch for patch {pos}")
    if download:
        put(folder, pos, data)
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["download", "verify", "derive"])
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    if args.action == "derive":
        args.folder.mkdir(parents=True, exist_ok=True)
        data = derive(args.folder, chunk(INDEX_START, INDEX_BYTES))
        dest = args.folder / "cloudsen12.csv"
        with dest.open("xb") as output:
            output.write(data)
        manifest(data)
        if PANEL.exists() and data != PANEL.read_bytes():
            raise ValueError("derived panel differs")
        print("panel", digest(data))
        return
    download = args.action == "download"
    if download:
        args.folder.mkdir(parents=True, exist_ok=True)
    for row in manifest(PANEL.read_bytes()):
        checked(args.folder, row, download)
        print(row["position"], row["id"], flush=True)


if __name__ == "__main__":
    main()

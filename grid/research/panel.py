"""Rebuild the CloudSEN12 location split from one pinned metadata range."""

from __future__ import annotations

import argparse
import csv
import io
import itertools
import json
import math
import re
from collections import Counter
from pathlib import Path

from transfer import source

STUDY = Path(__file__).resolve().parents[1] / "study"
SITES = STUDY / "sites.csv"
PLANS = {
    "test": (6, "2020", source.ZONES),
    "validation": (3, "2019", ("AF", "AS", "NA")),
    "train": (20, "2019", ("AF", "AS", "NA")),
}
FIELDS = (
    "role",
    "position",
    "id",
    "zone",
    "clear",
    "bin",
    "lon",
    "lat",
    "cell_x",
    "cell_y",
    "record_start",
    "record_bytes",
)
PATTERN = re.compile(r"(ROI_\d{5})__(\d{4})\d{4}T\d{6}_\d{8}T\d{6}_(T[A-Z0-9]{5})")
RADIUS_KM = 6371
MIN_KM = 100


def prior_ids():
    return {r["id"].split("__")[0] for r in source.manifest(source.PANEL.read_bytes())}


def parse_id(name):
    m = PATTERN.fullmatch(name)
    if m is None:
        raise ValueError("unexpected acquisition identifier")
    return m.groups()


def coordinates(row):
    lon, lat = map(float, (row["lon"], row["lat"]))
    if not -180 <= lon <= 180 or not -90 <= lat <= 90:
        raise ValueError("invalid coordinates")
    cell = (math.floor((lon + 180) / 3), math.floor((lat + 90) / 2))
    a, b = math.radians(lon), math.radians(lat)
    center = tuple(
        RADIUS_KM * v for v in (math.cos(a) * math.cos(b), math.sin(a) * math.cos(b), math.sin(b))
    )
    return cell, center


def site(record):
    name = record["tortilla:id"]
    if parse_id(name)[0] != record["roi_id"]:
        raise ValueError("inconsistent region identifier")
    wkt = record["stac:centroid"]
    if not wkt.startswith("POINT (") or not wkt.endswith(")"):
        raise ValueError("expected a point")
    lon, lat = wkt[7:-1].split()
    row = dict(
        id=name,
        zone=record["equi_zone"],
        clear=record["clear_percentage"],
        lon=lon,
        lat=lat,
        record_start=record["tortilla:offset"],
        record_bytes=record["tortilla:length"],
    )
    (row["cell_x"], row["cell_y"]), _ = coordinates(row)
    return row


class Separation:
    """Track all acquisitions of excluded ROIs as well as selected locations."""

    def __init__(self):
        self.rois = set()
        self.tiles = set()
        self.cells = set()
        self.centers = []
        self.nearest = math.inf

    def take(self, row, *, exclude=False):
        roi, _, tile = parse_id(row["id"])
        cell, center = coordinates(row)
        if not exclude:
            if roi in self.rois or tile in self.tiles or cell in self.cells:
                return False
            d = min((math.dist(c, center) for c in self.centers), default=math.inf)
            if d < MIN_KM:
                return False
            self.nearest = min(self.nearest, d)
        self.rois.add(roi)
        self.tiles.add(tile)
        self.cells.add(cell)
        self.centers.append(center)
        return True


def rank(row, role):
    name = row["id"]
    return source.digest(f"SwathPack/grid/v1/{role}/{name}".encode()), name


def select(records):
    prior = prior_ids()
    history = Separation()
    groups = {}
    for r in records:
        if r["roi_id"] in prior:
            history.take(site(r), exclude=True)
            continue
        pct = r["clear_percentage"]
        zone = r["equi_zone"]
        if (
            r["label_type"] == "high"
            and r["stac:raster_shape"] == [512, 512]
            and zone in source.ZONES
            and isinstance(pct, int)
            and 0 <= pct <= 100
        ):
            item = site(r)
            year = parse_id(item["id"])[1]
            item["bin"] = min(pct // 20, 4)
            groups.setdefault((year, zone, item["bin"]), []).append(item)
    if prior != history.rois:
        raise ValueError("missing prior region(s)")
    excluded = len(history.centers)
    result = []
    for role, (quota, year, zones) in PLANS.items():
        position = 0
        for zone, bucket in itertools.product(zones, range(5)):
            candidates = groups.get((year, zone, bucket), [])
            count = 0
            for item in sorted(candidates, key=lambda r: rank(r, role)):
                if not history.take(item):
                    continue
                result.append(dict(role=role, position=position, **item))
                position += 1
                count += 1
                if count == quota:
                    break
            if count != quota:
                raise ValueError(f"not enough locations for {role}/{zone}/{bucket}")
    return result, excluded, history.nearest


def encode(rows, fields=FIELDS):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("ascii")


def decode(payload, fields=FIELDS):
    reader = csv.DictReader(io.StringIO(payload.decode("ascii")), strict=True)
    if tuple(reader.fieldnames or ()) != fields:
        raise ValueError("unexpected field names")
    rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError("ragged table")
    return rows


def layout():
    for role, (quota, year, zones) in PLANS.items():
        for pos in range(len(zones) * 5 * quota):
            yield role, pos, year, zones[pos // (5 * quota)], pos // quota % 5


def validate(payload):
    rows = decode(payload)
    history = Separation()
    history.rois.update(prior_ids())
    intervals = []
    for row, (role, pos, year, zone, bucket) in zip(rows, layout(), strict=True):
        start, size = int(row["record_start"]), int(row["record_bytes"])
        clear = int(row["clear"])
        if (
            row["role"] != role
            or int(row["position"]) != pos
            or row["zone"] != zone
            or parse_id(row["id"])[1] != year
            or not 0 <= clear <= 100
            or min(4, clear // 20) != bucket
            or int(row["bin"]) != bucket
            or coordinates(row)[0] != (int(row["cell_x"]), int(row["cell_y"]))
            or not 200 <= start <= source.INDEX_START - size
            or not 208 <= size <= 4 * 2**20
            or not history.take(row)
        ):
            raise ValueError(f"bad location at {role}/{pos}")
        intervals.append((start, start + size))
    if any(left[1] > right[0] for left, right in itertools.pairwise(sorted(intervals))):
        raise ValueError("overlapping records")
    return rows


def sites(role):
    if role not in PLANS:
        raise ValueError("unknown split")
    payload = SITES.read_bytes()
    lock = json.loads((STUDY / "split.json").read_bytes())
    if source.digest(payload) != lock["sites_sha256"]:
        raise ValueError("changed locations")
    return [r for r in validate(payload) if r["role"] == role]


def rebuild(index):
    if len(index) != source.INDEX_BYTES or source.digest(index) != source.INDEX_SHA:
        raise ValueError("unexpected index")
    rows, excluded, nearest = select(source.parquet(index))
    manifest = encode(rows)
    validate(manifest)
    info = {
        "source": source.PART,
        "index_sha256": source.digest(index),
        "original_panel_sha256": source.digest(source.PANEL.read_bytes()),
        "previous_acquisitions_excluded": excluded,
        "sites_sha256": source.digest(manifest),
        "minimum_chord_km": round(nearest, 4),
        "sites": Counter(row["role"] for row in rows),
        "scope": "CloudSEN12 part 0000 / selection v1",
    }
    return {"sites.csv": manifest, "split.json": (json.dumps(info, indent=2) + "\n").encode()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, help="local copy of the 813,515-byte index range")
    p.add_argument("--output", type=Path, help="write to a fresh directory instead of checking")
    args = p.parse_args()
    index = (
        args.index.read_bytes()
        if args.index
        else source.chunk(source.INDEX_START, source.INDEX_BYTES)
    )
    for name, data in rebuild(index).items():
        if args.output:
            args.output.mkdir(parents=True, exist_ok=True)
            with (args.output / name).open("xb") as f:
                f.write(data)
        elif data != (STUDY / name).read_bytes():
            raise ValueError(f"different {name}")
        print(name, source.digest(data))


if __name__ == "__main__":
    main()

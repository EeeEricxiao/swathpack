"""Second spatial check using raw TIFF tags and blocked all-pairs distances.

Uses neither the TIFF library, the ECEF transform nor the nearest-neighbor
index of the partition builder. Only reads the public manifest and headers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import zipfile
from pathlib import Path

import numpy as np
import pyproj
from scipy.spatial.distance import cdist

from .assets import ARCHIVE
from .boundary import LOCK, MEMBERS
from .geography import PILOTS
from .stage import manifest


def center(buf):
    if buf[:4] != b"II*\x00":
        raise ValueError("expected little-endian classic TIFF")
    ifd = struct.unpack_from("<I", buf, 4)[0]
    n = struct.unpack_from("<H", buf, ifd)[0]
    tags = {}
    for i in range(n):
        t, kind, count, offset = struct.unpack_from("<HHII", buf, ifd + 2 + i * 12)
        if t in {33550, 33922, 34735}:
            fmt = "H" if t == 34735 else "d"
            if kind != (3 if t == 34735 else 12) or count > 4096 or t in tags:
                raise ValueError("bad georeference tag")
            tags[t] = struct.unpack_from(f"<{count}{fmt}", buf, offset)
    scale = tags[33550]
    tie = tags[33922]
    keys = tags[34735]
    inline = {
        keys[i]: keys[i + 3]
        for i in range(4, 4 + 4 * keys[3], 4)
        if keys[i + 1] == 0 and keys[i + 2] == 1
    }
    if inline[1025] != 1 or not 32601 <= inline[3072] <= 32660:
        raise ValueError("geographic tag outside the expected data")
    return (inline[3072], tie[3] + scale[0] * (32 - tie[0]), tie[4] + scale[1] * (tie[1] - 32))


def geodetic(projected):
    a = np.array(projected, dtype=np.float64)
    coords = np.zeros((len(a), 2), dtype=np.float64)
    for code in np.unique(a[:, 0]):
        select = a[:, 0] == code
        inverse = pyproj.Proj(int(code))
        ll = inverse(a[select, 1], a[select, 2], inverse=True, errcheck=True)
        coords[select] = np.column_stack(ll)
    return coords


def cartesian(coords):
    longitude, latitude = np.deg2rad(coords).T
    earth = pyproj.CRS.from_epsg(4326).ellipsoid
    ratio = (earth.semi_minor_metre / earth.semi_major_metre) ** 2
    c = np.cos(latitude)
    s = np.sin(latitude)
    radius = earth.semi_major_metre / np.sqrt(c * c + ratio * s * s)
    return np.column_stack(
        [radius * c * np.cos(longitude), radius * c * np.sin(longitude), ratio * radius * s]
    )


def brute(points, subset):
    selected = points[subset]
    if not len(selected):
        raise ValueError("empty subset")
    return np.concatenate(
        [cdist(points[k : k + 256], selected).min(axis=1) for k in range(0, len(points), 256)]
    )


def check(items, coords, lock):
    ids = np.floor((coords + [180, 90]) / [3, 2]).astype(int)
    if not np.array_equal(ids, np.array([i.cell for i in items])):
        raise ValueError("inverse projection changes a cell")
    points = cartesian(coords)
    roles = np.array([i.role for i in items])
    pilots = np.array([i.member.split("/")[-1] in PILOTS for i in items])
    if pilots.sum() != 3:
        raise ValueError("unexpected pilot count")
    # A single vectorized comparison to every higher-priority split is
    # enough to reconstruct all exclusion decisions from the final labels.
    distances = {"pilot": brute(points, pilots)}
    for role in ("test", "validation"):
        distances[role] = brute(points, roles == role)
    seen = {i.pixels for i in items if i.member.split("/")[-1] in PILOTS}
    for j, item in enumerate(items):
        x, y = item.cell
        key = hashlib.sha256(f"SwathPack/regions/v1/{x}/{y}".encode()).hexdigest()[:16]
        raw = ["test", "test", "validation", *(["train"] * 7)][int(key, 16) % 10]
        wanted = raw
        if pilots[j]:
            wanted = "pilot"
        elif distances["pilot"][j] <= 10000:
            wanted = "near-pilot"
        elif item.pixels in seen:
            wanted = "duplicate"
        elif raw != "test" and distances["test"][j] <= 10000:
            wanted = "near-test"
        elif raw == "train" and distances["validation"][j] <= 10000:
            wanted = "near-validation"
        if item.role != wanted:
            raise ValueError(f"chip {j}: expected {wanted}, saw {item.role}")
        seen.add(item.pixels)
    minima = {}
    for a, b in [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
        ("train", "pilot"),
        ("validation", "pilot"),
        ("test", "pilot"),
    ]:
        key = a + "/" + b
        d = float(distances[b][roles == a].min())
        if d <= 10000 or abs(lock["minimum_separation_metres"][key] - d) > 0.000501:
            raise ValueError(f"wrong separation for {key}")
        minima[key] = round(d, 3)
    return minima


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--directory", type=Path, default=LOCK.parent)
    a = p.parse_args()
    lock = json.loads((a.directory / LOCK.name).read_bytes())
    items = manifest((a.directory / MEMBERS.name).read_bytes(), lock)
    projected = []
    with zipfile.ZipFile(a.archive) as z:
        for row in items:
            with z.open(row.member) as member:
                projected.append(center(member.read(row.prefix)))
    print(len(projected), "raw headers", flush=True)
    print(json.dumps(check(items, geodetic(projected), lock), indent=2))


if __name__ == "__main__":
    main()

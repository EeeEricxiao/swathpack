"""Map the centers of raw EuroSAT chips to cells without consulting class labels."""

from __future__ import annotations

import hashlib
import io
import math
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pyproj
import tifffile
from scipy.spatial import cKDTree

PILOTS = frozenset({"Forest_2230.tif", "Forest_1739.tif", "Forest_343.tif"})
DISTANCE = 10_000
SHAPE = (64, 64, 13)
PIXEL_BYTES = math.prod(SHAPE) * 2
ROLES = ("train", "validation", "test")


def cell(lon: float, lat: float) -> tuple[int, int]:
    if not -180 <= lon < 180 or not -90 <= lat < 90:
        raise ValueError("invalid center")
    return math.floor((lon + 180) / 3), math.floor((lat + 90) / 2)


def bucket(ix: int, iy: int) -> str:
    digest = hashlib.sha256(f"SwathPack/regions/v1/{ix}/{iy}".encode("ascii")).digest()
    key = int.from_bytes(digest[:8], "big") % 10
    return "test" if key < 2 else "validation" if key == 2 else "train"


@dataclass(frozen=True)
class Chip:
    path: str
    sha256: str
    pixel_sha256: str
    prefix: int
    lon: float
    lat: float

    @property
    def name(self):
        return self.path.rsplit("/", 1)[-1]

    @property
    def region(self):
        return cell(self.lon, self.lat)


@lru_cache(maxsize=64)
def transformer(source: int, target: int):
    if pyproj.network.is_network_enabled():
        raise RuntimeError("set PROJ_NETWORK=OFF for a fully local split")
    return pyproj.Transformer.from_crs(source, target, always_xy=True, allow_ballpark=False)


def inspect(path: str, raw: bytes) -> Chip:
    """Validate layout and hash the sample bytes. No decoding or resizing is needed."""
    with tifffile.TiffFile(io.BytesIO(raw)) as tif:
        page = tif.pages[0]
        if (
            len(tif.pages) != 1
            or tif.byteorder != "<"
            or page.shape != SHAPE
            or page.dtype != np.dtype("uint16")
            or int(page.compression) != 1
            or int(page.planarconfig) != 1
            or page.is_tiled
            or not page.is_contiguous
            or page.bitspersample != 16
        ):
            raise ValueError(f"unsupported layout in {path}")
        offset = int(page.dataoffsets[0])
        if not (
            8 <= offset <= 65535
            and sum(page.databytecounts) == PIXEL_BYTES
            and offset + PIXEL_BYTES == len(raw)
        ):
            raise ValueError(f"expected a contiguous uint16 tail in {path}")
        t = page.geotiff_tags
        if not t or int(t.get("GTRasterTypeGeoKey", 0)) != 1:
            raise ValueError(f"missing GeoTIFF area metadata in {path}")
        epsg = int(t["ProjectedCSTypeGeoKey"])
        if not 32601 <= epsg <= 32660:
            raise ValueError(f"expected northern WGS84 UTM in {path}")
        sx, sy, _ = t["ModelPixelScale"]
        col, row, _, x, y, _ = t["ModelTiepoint"]
        if not (sx > 0 and sy > 0 and math.isfinite(sx + sy)):
            raise ValueError(f"bad pixel scales in {path}")
        x += sx * (SHAPE[1] / 2 - col)
        y -= sy * (SHAPE[0] / 2 - row)
        lon, lat = transformer(epsg, 4326).transform(x, y, errcheck=True)
        cell(lon, lat)
    return Chip(
        path,
        hashlib.sha256(raw).hexdigest(),
        hashlib.sha256(memoryview(raw)[offset:]).hexdigest(),
        offset,
        lon,
        lat,
    )


def coordinates(rows: list[Chip]) -> np.ndarray:
    """Earth-centered distances cover cell and UTM-zone boundaries."""
    lon = np.array([x.lon for x in rows], dtype=np.float64)
    lat = np.array([x.lat for x in rows], dtype=np.float64)
    return np.stack(
        transformer(4979, 4978).transform(lon, lat, np.zeros_like(lon), errcheck=True), axis=1
    )


def nearest(points: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    if not len(anchors):
        raise ValueError("empty reference set")
    return cKDTree(anchors).query(points, k=1, workers=1)[0]


def assign(chips: list[Chip]) -> list[str]:
    if not chips or [x.path for x in chips] != sorted({x.path for x in chips}):
        raise ValueError("paths must be unique and sorted")
    if {c.name for c in chips if c.name in PILOTS} != PILOTS:
        raise ValueError("missing pilot")
    xyz = coordinates(chips)
    pilots = np.array([c.name in PILOTS for c in chips])
    near = nearest(xyz, xyz[pilots]) <= DISTANCE
    seen = {row.pixel_sha256 for row in chips if row.name in PILOTS}
    labels = []
    for i, c in enumerate(chips):
        if pilots[i]:
            tag = "pilot"
        elif near[i]:
            tag = "near-pilot"
        elif c.pixel_sha256 in seen:
            tag = "duplicate"
        else:
            tag = bucket(*c.region)
        labels.append(tag)
        seen.add(c.pixel_sha256)

    for lower, upper in [("validation", "test"), ("train", "test"), ("train", "validation")]:
        high = np.array([tag == upper for tag in labels])
        d = nearest(xyz, xyz[high])
        for i, tag in enumerate(labels):
            if tag == lower and d[i] <= DISTANCE:
                labels[i] = "near-" + upper
    return labels


def audit(chips: list[Chip], labels: list[str]) -> dict:
    """Recheck every retained pair of populations and the pilot buffer."""
    xyz = coordinates(chips)
    digests = {row.pixel_sha256 for row in chips if row.name in PILOTS}
    groups = {}
    regions = {}
    for name in (*ROLES, "pilot"):
        keep = np.array([s == name for s in labels])
        chosen = [c for c, k in zip(chips, keep, strict=True) if k]
        groups[name] = xyz[keep]
        if not chosen:
            raise ValueError(f"empty group {name}")
        if name == "pilot":
            continue
        for row in chosen:
            if row.pixel_sha256 in digests:
                raise ValueError("identical raster in selected files")
            if bucket(*row.region) != name or row.name in PILOTS:
                raise ValueError("wrong cell membership")
            digests.add(row.pixel_sha256)
        regions[name] = {c.region for c in chosen}
    distances = {}
    for i, a in enumerate(ROLES):
        for b in (*ROLES[i + 1 :], "pilot"):
            if b != "pilot" and regions[a] & regions[b]:
                raise ValueError("geographic cell leakage")
            distance = float(nearest(groups[a], groups[b]).min())
            if distance <= DISTANCE:
                raise ValueError(f"buffer violation for {a}/{b}")
            distances[a + "/" + b] = round(distance, 3)
    return {
        "counts": dict(sorted(Counter(labels).items())),
        "cells": {k: len(v) for k, v in regions.items()},
        "minimum_separation_metres": distances,
    }

"""Join per-codec measurements by source, model ID and traversal position.

The published size records and independent checks contain no timings.
Durations move to their own file so exact replication can check every bit
count and CRC without also requiring identical wall times.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from . import export, images, panel

ROOT = panel.STUDY.parents[1]
OLD = ROOT / "models/eurosat-v1.swn"
LEAD = "full-53"
PRIMARY = "select"
NATIVE = (*export.SOURCES, "eurosat-v1")
CANDIDATES = ("plain", "shift", "grid", "spectral")
EXTERNAL = (*CANDIDATES, "jxl-v1", PRIMARY)
METHODS = (*NATIVE, *EXTERNAL)
SAMPLES = 53248
HEADER = 196
PER_SITE = 36
CHIP = ("site", "chip", "sha256", "crc32")
BASE = ("site", "chip", "sha256", "source_crc32", "selected")
SIZE = (*BASE, *(f"{k}_{v}" for k in METHODS for v in ("bytes", "crc32")))
TIMES = ("site", "chip", *(f"{k}_{v}_ns" for k in METHODS for v in ("encode", "decode")))
META = (
    "site",
    "chip",
    "sha256",
    "packed_sha256",
    "packed_crc32",
    "bytes",
    "side_bytes",
    "shift",
    "fine",
    "medium",
    "coarse",
)
BENCH = (
    "position",
    "source_crc32",
    "model_crc32",
    "packed_crc32",
    "bytes",
    "tile_bytes",
    "encode_ns",
    "decode_ns",
)
OTHER = (
    "position",
    "source_crc32",
    "selected",
    *(f"{k}_{v}" for k in EXTERNAL for v in ("bytes", "crc32", "encode_ns", "decode_ns")),
)
READERS = {"joint": LEAD, "spatial": "spatial-53"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def model_ids():
    ids = {}
    for name, path in export.FILES.items():
        run, _ = export.SOURCES[name]
        data = export.load_weights(
            name,
            (images.RECORDS / f"fit-{run}.json").read_bytes(),
            (images.RECORDS / f"calibration-{run}.json").read_bytes(),
            path.read_bytes(),
        )
        ids[name] = data[-4:][::-1].hex()
    original = OLD.read_bytes()
    lock = json.loads((ROOT / "study/freeze.json").read_bytes())
    if sha(original) != lock["files"]["models/eurosat-v1.swn"]:
        raise ValueError("wrong original model")
    ids["eurosat-v1"] = original[-4:][::-1].hex()
    if len(set(ids.values())) != len(NATIVE):
        raise ValueError("model ID collision")
    return ids


def check_role(role):
    if role not in {"validation", "test"}:
        raise ValueError("invalid split")
    if role == "test" and not (panel.STUDY / "freeze.json").is_file():
        raise ValueError("freeze the study before test evaluation")
    return len(panel.sites(role)) * PER_SITE


def rows(path, fields, count):
    table = panel.decode(path.read_bytes(), fields)
    if len(table) != count:
        raise ValueError(f"expected {count} rows at {path}")
    return table


def identity(row, i):
    if (row["site"], row["chip"]) != tuple(map(str, divmod(i, PER_SITE))):
        raise ValueError(f"wrong file order at {i}")


def combine(role, streams, work, output):
    count = check_role(role)
    spec = stream_info(role)
    chips_path = streams / role / "chips.csv"
    if sha(chips_path.read_bytes()) != spec["sha256"]["chips.csv"]:
        raise ValueError("changed input order")
    chips = rows(chips_path, CHIP, count)
    sizes = []
    times = []
    for i, c in enumerate(chips):
        identity(c, i)
        sizes.append(
            dict(site=c["site"], chip=c["chip"], sha256=c["sha256"], source_crc32=c["crc32"])
        )
        times.append(dict(site=c["site"], chip=c["chip"]))
    ids = model_ids()
    for k in NATIVE:
        table = rows(work / f"{role}-{k}.csv", BENCH, count)
        for i, r in enumerate(table):
            if (
                r["position"] != str(i)
                or r["source_crc32"] != chips[i]["crc32"]
                or r["model_crc32"] != ids[k]
                or int(r["bytes"]) != 44 + HEADER + int(r["tile_bytes"])
            ):
                raise ValueError(f"native reader disagreement for {k} at {i}")
            sizes[i][f"{k}_bytes"] = r["bytes"]
            sizes[i][f"{k}_crc32"] = r["packed_crc32"]
            for v in ("encode_ns", "decode_ns"):
                times[i][f"{k}_{v}"] = r[v]
    for i, r in enumerate(rows(work / f"{role}-external.csv", OTHER, count)):
        if r["position"] != str(i) or r["source_crc32"] != chips[i]["crc32"]:
            raise ValueError(f"wrong control source at {i}")
        sizes[i]["selected"] = r["selected"]
        for col in OTHER[3:]:
            dest = times if col.endswith("_ns") else sizes
            dest[i][col] = r[col]
    output.mkdir(exist_ok=True, parents=True)
    blobs = {
        f"{role}.csv": panel.encode(sizes, SIZE),
        f"{role}-times.csv": panel.encode(times, TIMES),
    }
    for family in READERS:
        name = f"{role}-{family}-conformance.csv"
        blobs[name] = (work / name).read_bytes()
    check(role, blobs)
    for name, blob in blobs.items():
        images.store(output / name, blob)
        print(name, sha(blob))


def stream_info(role):
    info = json.loads((images.RECORDS / f"{role}-streams.json").read_bytes())
    if (
        info["role"] != role
        or info["chips"] != check_role(role)
        or info["sites"] * PER_SITE != info["chips"]
        or info["samples"] != SAMPLES
        or info["header_bytes"] != HEADER
        or info["sources_sha256"] != sha((images.RECORDS / f"{role}-sources.csv").read_bytes())
        or len(images.sources(role)) != info["sites"]
    ):
        raise ValueError("invalid stream record")
    return info


def count_value(s, lo, hi):
    if not s.isdecimal() or not lo <= int(s) <= hi or str(int(s)) != s:
        raise ValueError("unexpected count")
    return int(s)


def verify_meta(code, records, info):
    if len(info) != len(records):
        raise ValueError("wrong number of decoder checks")
    for i, item in enumerate(info):
        identity(item, i)
        if (
            not re.fullmatch("[0-9a-f]{64}", item["packed_sha256"])
            or item["sha256"] != records[i]["sha256"]
            or item["bytes"] != records[i][f"{code}_bytes"]
            or item["packed_crc32"] != records[i][f"{code}_crc32"]
        ):
            raise ValueError(f"reader mismatch at {code}/{i}")
        length = int(item["bytes"])
        if item["shift"] == "-1":
            if (
                length != 44 + HEADER + 2 * SAMPLES + 1
                or item["side_bytes"] != "1"
                or any(item[k] != "0" for k in ("fine", "medium", "coarse"))
            ):
                raise ValueError("invalid literal trace")
            continue
        count_value(item["shift"], 0, 15)
        for k in ("fine", "medium", "coarse"):
            count_value(item[k], 1, 4096)
        extra = int(item["side_bytes"]) - (35 if code == LEAD else 2)
        if extra % 8 or not 0 <= extra <= 48 or length < 44 + HEADER + int(item["side_bytes"]) + 4:
            raise ValueError("invalid grid side information")


def check(role, blobs):
    info = stream_info(role)
    count = info["chips"]
    data = panel.decode(blobs[f"{role}.csv"], SIZE)
    if len(data) != count:
        raise ValueError("incomplete byte counts")
    times = panel.decode(blobs[f"{role}-times.csv"], TIMES)
    chips = []
    for i, (row, clock) in enumerate(zip(data, times, strict=True)):
        identity(row, i)
        identity(clock, i)
        if any(not re.fullmatch("[0-9a-f]{8}", row[k]) for k in SIZE if k.endswith("crc32")):
            raise ValueError("invalid CRC")
        if not re.fullmatch("[0-9a-f]{64}", row["sha256"]):
            raise ValueError("invalid input digest")
        chips.append(
            dict(
                site=row["site"], chip=row["chip"], sha256=row["sha256"], crc32=row["source_crc32"]
            )
        )
        for method in NATIVE:
            count_value(row[f"{method}_bytes"], 44 + HEADER + 5, 44 + HEADER + 1 + 2 * SAMPLES)
        for method in EXTERNAL:
            count_value(row[f"{method}_bytes"], HEADER + 5, 2**20)
        best = min(CANDIDATES, key=lambda k: int(row[f"{k}_bytes"]))
        if best != row["selected"] or int(row["select_bytes"]) != 1 + int(row[f"{best}_bytes"]):
            raise ValueError(f"invalid charged choice at {i}")
        for name in TIMES[2:]:
            count_value(clock[name], 1, 3600 * 10**9)
        if int(clock["select_encode_ns"]) < sum(int(clock[f"{k}_encode_ns"]) for k in CANDIDATES):
            raise ValueError("selector skipped encoder time")
    if sha(panel.encode(chips, CHIP)) != info["sha256"]["chips.csv"]:
        raise ValueError("file identities changed")
    traces = {}
    for family, code in READERS.items():
        traces[family] = panel.decode(blobs[f"{role}-{family}-conformance.csv"], META)
        verify_meta(code, data, traces[family])
    return data, times, traces


def load(role, folder=images.RECORDS):
    suffixes = ["", "-times", *(f"-{k}-conformance" for k in READERS)]
    names = [f"{role}{s}.csv" for s in suffixes]
    return check(role, {n: (folder / n).read_bytes() for n in names})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=["validation", "test"])
    p.add_argument("streams", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    combine(a.role, a.streams, a.work, a.output)


if __name__ == "__main__":
    main()

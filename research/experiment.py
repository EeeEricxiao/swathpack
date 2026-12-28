"""Collect size, timing and independent decoder records for the locked experiment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import tempfile
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

from . import assets, layout, scores, stage
from .reference import MODEL, Decoder

COLUMNS = [
    "position",
    "source_crc32",
    "model_crc32",
    "packed_crc32",
    "bytes",
    "tile_bytes",
    "encode_ns",
    "decode_ns",
]
LOCK = scores.STUDY / "freeze.json"


def inventory():
    root = scores.ROOT
    files = [
        root / "Cargo.toml",
        root / "Cargo.lock",
        *(root / "src").rglob("*.rs"),
        *(root / "research").glob("*.py"),
        *scores.MODELS.values(),
        *(
            scores.STUDY / name
            for name in [
                "regions.csv",
                "protocol.md",
                "split.json",
                "training.md",
                "measurement.md",
            ]
        ),
        *(
            scores.RECORDS / name
            for name in [
                "calibration-37.json",
                "calibration-83.json",
                "calibration-149.json",
                "fit-37.json",
                "fit-83.json",
                "fit-149.json",
                "repeat-37.json",
                "filters.json",
                "stream-train.json",
                "stream-validation.json",
                "tune.json",
                "validation.csv",
                "validation-summary.json",
            ]
        ),
    ]
    return {
        p.relative_to(root).as_posix(): layout.sha(p)
        for p in sorted(files, key=lambda p: p.relative_to(root).as_posix())
    }


def freeze():
    scores.model_crcs()
    scores.check("validation", scores.score("validation"), False)
    document = {
        "format": 1,
        "lead": scores.LEAD,
        "primary_comparator": scores.PRIMARY,
        "standard_comparator": scores.STANDARD,
        "files": inventory(),
    }
    with LOCK.open("x", encoding="ascii", newline="\n") as f:
        f.write(json.dumps(document, indent=2) + "\n")


def verify():
    spec = json.loads(LOCK.read_bytes())
    if (
        spec["format"] != 1
        or spec["lead"] != scores.LEAD
        or spec["primary_comparator"] != scores.PRIMARY
        or spec["standard_comparator"] != scores.STANDARD
        or spec["files"] != inventory()
    ):
        raise ValueError("the study snapshot differs from the pre-test lock")
    print("Verified pre-test inventory", layout.sha(LOCK), flush=True)


def holdout(archive, streams, out):
    lock, items = stage.load()
    if assets.verify(archive) != lock["archive_sha256"]:
        raise ValueError("incorrect test source")
    with zipfile.ZipFile(archive) as f:
        record = stage.stage(f, items, "test", streams, lock)
    with (out / "stream-test.json").open("x", encoding="ascii", newline="\n") as f:
        f.write(json.dumps(record, indent=2) + "\n")
    print(record)


def fingerprints(streams, role):
    values = {
        chip.index: f"{zlib.crc32(raw):08x}" for chip, raw in stage.read_stream(streams, role)
    }
    if list(values) != [chip.index for chip in scores.membership(role)]:
        raise ValueError("inconsistent input order")
    return values


def run_native(bench, streams, role, out, workers):
    if not 1 <= workers <= 16:
        raise ValueError("choose 1..16 workers")
    fingerprints(streams, role)
    scores.model_crcs()
    for name, model in scores.MODELS.items():
        print(role, name, flush=True)
        subprocess.run(
            [bench, model, streams / role, str(workers), out / f"{name}-{role}.csv"], check=True
        )


def native_rows(source, ids, model_crc):
    with source.open(encoding="ascii", newline="") as f:
        table = csv.DictReader(f)
        if table.fieldnames != COLUMNS:
            raise ValueError("unexpected benchmark columns")
        for i, (record, source_crc) in enumerate(zip(table, ids.values(), strict=True)):
            if (
                set(record) != set(COLUMNS)
                or record["position"] != str(i)
                or record["source_crc32"] != source_crc
                or record["model_crc32"] != model_crc
                or int(record["bytes"]) != scores.HEADER + 44 + int(record["tile_bytes"])
                or min(int(record["encode_ns"]), int(record["decode_ns"])) <= 0
            ):
                raise ValueError(f"invalid native record {i}")
            yield record


def external_rows(source, ids, methods):
    with source.open(encoding="ascii", newline="") as f:
        data = csv.reader(f)
        header = scores.fields(methods)
        if next(data, None) != header:
            raise ValueError("unexpected external profiles")
        for row, (i, crc) in zip(data, ids.items(), strict=True):
            if len(row) != len(header) or row[:2] != [str(i), crc]:
                raise ValueError(f"wrong external source at {i}")
            yield row[2:]


def merge(streams, role, out):
    ids = fingerprints(streams, role)
    model_ids = scores.model_crcs()
    controls = scores.competitors()
    keys = [*model_ids, *controls, *scores.MATCHED]
    native = [
        native_rows(out / f"{key}-{role}.csv", ids, model) for key, model in model_ids.items()
    ]
    vendors = external_rows(out / f"external-{role}.csv", ids, controls)
    matched = external_rows(out / f"matched-{role}.csv", ids, scores.MATCHED)
    result = []
    for (i, crc), row, external, other in zip(
        ids.items(), zip(*native, strict=True), vendors, matched, strict=True
    ):
        lengths = [a[k] for a in row for k in ("bytes", "packed_crc32")]
        result.append([i, crc, *lengths, *external, *other])
    path = out / f"{role}.csv"
    with path.open("x", encoding="ascii", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(scores.fields(keys))
        writer.writerows(result)
    with path.open(encoding="ascii", newline="") as f:
        scores.read_lengths(f, scores.membership(role), keys)
    print(len(result), len(keys), "verified streams per file", layout.sha(path), flush=True)


def sample(root):
    selection = scores.panel(scores.membership("test"))
    keep = set(selection)
    images = {p.index: raw for p, raw in stage.read_stream(root, "test") if p.index in keep}
    if len(images) != scores.PANEL:
        raise ValueError("incomplete timing panel")
    return {idx: images[idx] for idx in selection}


def latency(bench, streams, out):
    selection = sample(streams)
    model = scores.model_crcs()[scores.LEAD]
    ids = {i: f"{zlib.crc32(raw):08x}" for i, raw in selection.items()}
    result = []
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        with (
            (folder / "headers.bin").open("xb") as meta,
            (folder / "pixels.raw").open("xb") as pixels,
        ):
            for raw in selection.values():
                meta.write(raw[: scores.HEADER])
                pixels.write(raw[scores.HEADER :])
        for rep in range(scores.REPEATS):
            path = out / f"pass-{rep + 1}.csv"
            subprocess.run([bench, MODEL, folder, "1", path], check=True)
            for i, rec in zip(ids, native_rows(path, ids, model), strict=True):
                result.append(
                    [
                        rep + 1,
                        i,
                        ids[i],
                        rec["packed_crc32"],
                        rec["bytes"],
                        rec["encode_ns"],
                        rec["decode_ns"],
                    ]
                )
    path = out / "timing.csv"
    with path.open("x", encoding="ascii", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["repeat", "id", "source_crc32", "packed_crc32", "bytes", "encode_ns", "decode_ns"]
        )
        writer.writerows(result)
    with (out / "test.csv").open(encoding="ascii", newline="") as f:
        print(scores.speed(path, scores.membership("test"), csv.DictReader(f)))


@cache
def reader():
    return Decoder(MODEL.read_bytes())


def independent(request):
    cli, folder, pos, item, reference = request
    with (folder / "headers.bin").open("rb") as meta, (folder / "pixels.raw").open("rb") as pixels:
        meta.seek(pos * scores.HEADER)
        pixels.seek(pos * 2 * scores.SAMPLES)
        raw = meta.read(scores.HEADER) + pixels.read(2 * scores.SAMPLES)
    item.check(raw)
    with tempfile.TemporaryDirectory() as temp:
        source = Path(temp) / "source.tif"
        archive = source.with_suffix(".swp")
        source.write_bytes(raw)
        subprocess.run([cli, "pack", source, archive], capture_output=True, check=True)
        data = archive.read_bytes()
    reconstructed = reader().unpack(data)
    if (
        reconstructed != raw
        or reference["id"] != str(item.index)
        or reference[scores.LEAD] != str(len(data))
        or reference[scores.LEAD + "-crc32"] != f"{zlib.crc32(data):08x}"
    ):
        raise ValueError(f"independent decode failed at {item.index}")
    return [
        item.index,
        len(data),
        hashlib.sha256(data).hexdigest(),
        hashlib.sha256(reconstructed).hexdigest(),
    ]


def conformance(cli, streams, out, workers):
    if not 1 <= workers <= 16:
        raise ValueError("choose 1..16 workers")
    dest = out / "conformance.csv"
    if dest.exists():
        raise FileExistsError(dest)
    with (out / "test.csv").open(encoding="ascii", newline="") as f:
        table = list(csv.DictReader(f))
    items = stage.selected(stage.load()[1], "test")
    tasks = [
        (cli, streams / "test", pos, item, reference)
        for pos, (item, reference) in enumerate(zip(items, table, strict=True))
    ]
    result = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(independent, tasks, chunksize=4):
            result.append(row)
            if len(result) % 256 == 0:
                print(len(result), "/", len(tasks), flush=True)
    if [item.index for item in items] != [x[0] for x in result]:
        raise ValueError("missing conformance chip")
    with dest.open("x", encoding="ascii", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "bytes", "packed_sha256", "recovered_sha256"])
        writer.writerows(result)
    print(len(result), "complete files decoded independently", layout.sha(dest))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices=["freeze", "verify", "holdout", "native", "merge", "timing", "reference"]
    )
    p.add_argument("--streams", type=Path, default=Path("data/streams"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--archive", type=Path, default=assets.ARCHIVE)
    p.add_argument("--role", choices=("test", "validation"), default="validation")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--bench", default=os.environ.get("SWATH_BENCH", "swath-bench"))
    p.add_argument("--cli", default=os.environ.get("SWATH_CLI", "swathpack"))
    a = p.parse_args()
    if a.action == "freeze":
        freeze()
        return
    if a.action in ("holdout", "verify", "timing", "reference") or a.role == "test":
        verify()
    if a.action == "verify":
        return
    a.out.mkdir(exist_ok=True, parents=True)
    if a.action == "holdout":
        holdout(a.archive, a.streams, a.out)
    if a.action == "native":
        run_native(a.bench, a.streams, a.role, a.out, a.workers)
    if a.action == "merge":
        merge(a.streams, a.role, a.out)
    if a.action == "timing":
        latency(a.bench, a.streams, a.out)
    if a.action == "reference":
        conformance(a.cli, a.streams, a.out, a.workers)


if __name__ == "__main__":
    main()

"""Round-trip all 50 x 36 derived images with six prespecified codecs."""

from __future__ import annotations

import argparse
import csv
import io
import json
import struct
import subprocess
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import tifffile

from research import controls, experiment, matched, scores, tune

from . import source
from .report import COLUMNS, HEADER, METHODS, NATIVE, SAMPLES

ORDER = [*range(8), 9, 10, 11, 12, 8]


def prefix():
    """64 x 64 x 13 uint16, one strip, top left, twelve unspecified extra samples."""
    common = struct.pack("<2sHI13H24x", b"II", 42, 58, *[16] * 13)
    tags = [
        (256, 4, 1, 64),
        (257, 4, 1, 64),
        (258, 3, 13, 8),
        (259, 3, 1, 1),
        (262, 3, 1, 1),
        (273, 4, 1, HEADER),
        (277, 3, 1, 13),
        (278, 4, 1, 64),
        (279, 4, 1, 2 * SAMPLES),
        (284, 3, 1, 1),
        (338, 3, 12, 34),
    ]
    entries = b"".join(struct.pack("<HHII", *tag) for tag in tags)
    data = common + struct.pack("<H", len(tags)) + entries + b"\0" * 4
    if len(data) != HEADER:
        raise ValueError("bad TIFF header size")
    return data


def blocks(image):
    if image.shape != (13, 512, 512) or image.dtype != np.uint16:
        raise ValueError("expected thirteen bands of 512 x 512 unsigned words")
    central = image[:, 64:-64, 64:-64]
    raster = central[ORDER].transpose(1, 2, 0)
    if not np.array_equal(raster.transpose(2, 0, 1)[np.argsort(ORDER)], central):
        raise ValueError("band mapping is not reversible")
    pieces = raster.reshape(6, 64, 6, 64, 13).transpose(0, 2, 1, 3, 4).reshape(36, 64, 64, 13)
    for i, chip in enumerate(pieces):
        y, x = divmod(i, 6)
        if not np.array_equal(chip, raster[64 * y : 64 * (y + 1), 64 * x : 64 * (x + 1)]):
            raise ValueError("wrong crop")
        yield chip.astype("<u2", copy=False).tobytes()


def stage(folder, work):
    template = prefix()
    chips = []
    with (work / "pixels.raw").open("xb") as pixels, (work / "headers.bin").open("xb") as meta:
        for row in source.manifest(source.PANEL.read_bytes()):
            image = tifffile.imread(io.BytesIO(source.checked(folder, row)), maxworkers=1)
            for i, chip in enumerate(blocks(image)):
                data = template + chip
                chips.append([row["position"], i, source.digest(data), f"{zlib.crc32(data):08x}"])
                pixels.write(chip)
                meta.write(template)
    return chips


def crc(data):
    return f"{zlib.crc32(data):08x}"


def native(work, bench, workers, rows):
    model_crc = scores.model_crcs()
    for method in NATIVE:
        path = work / f"{method}.csv"
        subprocess.run([bench, scores.MODELS[method], work, str(workers), path], check=True)
        with path.open(encoding="ascii", newline="") as src:
            raw = csv.DictReader(src)
            if raw.fieldnames != experiment.COLUMNS:
                raise ValueError("wrong native fields")
            for i, (line, chip) in enumerate(zip(raw, rows, strict=True)):
                if (
                    line["position"] != str(i)
                    or line["model_crc32"] != model_crc[method]
                    or line["source_crc32"] != chip[3]
                    or int(line["bytes"]) != HEADER + 44 + int(line["tile_bytes"])
                ):
                    raise ValueError("inconsistent benchmark rows")
                chip.extend([line["bytes"], line["packed_crc32"]])


def external(request):
    work, offset, batch = request
    choices = {**controls.candidates(), **matched.methods()}
    with (work / "pixels.raw").open("rb") as pixels:
        pixels.seek(offset * SAMPLES * 2)
        for chip in batch:
            raw = prefix() + pixels.read(SAMPLES * 2)
            if source.digest(raw) != chip[2] or crc(raw) != chip[3]:
                raise ValueError("source changed")
            for name in METHODS[len(NATIVE) :]:
                ctrl = choices[name]
                payload = ctrl.encode(raw)
                if ctrl.decode(payload) != raw:
                    raise ValueError(f"byte mismatch in {name}, patch {chip[0]}, chip {chip[1]}")
                chip.extend([len(payload), crc(payload)])
    return batch


def measure(folder, work, bench, workers):
    if not 1 <= workers <= 16:
        raise ValueError("choose 1 to 16 workers")
    experiment.verify()
    if tune.versions() != json.loads((scores.RECORDS / "tune.json").read_bytes())["versions"]:
        raise ValueError("control environment changed")
    work.mkdir(parents=True)
    chips = stage(folder, work)
    print("Staged", len(chips), "chips", flush=True)
    native(work, bench, workers, chips)
    tasks = [(work, i, chips[i : i + 36]) for i in range(0, len(chips), 36)]
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for result in pool.map(external, tasks):
            rows.extend(result)
            if len(rows) % 180 == 0:
                print(len(rows), "/", len(chips), flush=True)
    if [r[:4] for r in rows] != [r[:4] for r in chips]:
        raise ValueError("missing transfer measurements")
    with (work / "transfer.csv").open("x", encoding="ascii", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    print(len(rows) * len(METHODS), "exact TIFF comparisons")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("bench", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    measure(a.folder, a.work, a.bench.resolve(), a.workers)


if __name__ == "__main__":
    main()

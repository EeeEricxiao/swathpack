"""Decode exported files independently, then recover their fitted side information."""

from __future__ import annotations

import argparse
import hashlib
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import lifting, model, panel, prepare
from .reader import Reader

FIELDS = (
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


def verify(reader, packed, chip):
    # Only packed bytes and trained weights enter the independent decoder.
    decoded = reader.unpack(packed, prepare.HEADER + 2 * prepare.SAMPLES)
    digest = hashlib.sha256(decoded).hexdigest()
    if digest != chip["sha256"] or len(decoded) != prepare.HEADER + 2 * prepare.SAMPLES:
        raise ValueError("decoded file differs from the staged input")
    tile = packed[44 + prepare.HEADER :]
    if not tile:
        raise ValueError("missing tile")
    result = {
        "site": chip["site"],
        "chip": chip["chip"],
        "sha256": digest,
        "packed_sha256": hashlib.sha256(packed).hexdigest(),
        "packed_crc32": f"{zlib.crc32(packed):08x}",
        "bytes": len(packed),
    }
    if not tile[0]:
        result.update(side_bytes=1, shift=-1, fine=0, medium=0, coarse=0)
    else:
        # Refit even though the decoder only needs the transmitted slopes.
        raster = np.frombuffer(decoded, "<u2", offset=prepare.HEADER).reshape(prepare.SHAPE)
        side, stacks = lifting.transform(raster, reader.spectral)
        header = side.pack()
        if not tile.startswith(header):
            raise ValueError("independent spectral fit differs from the packed header")
        a, b, c = (g.shape[1] * g.shape[2] for g in stacks)
        result.update(side_bytes=len(header), shift=side.shift, fine=a, medium=b, coarse=c)
    return result


def run(weights, role, streams, folder, output, workers):
    if not 1 <= workers <= 16:
        raise ValueError("choose 1 to 16 workers")
    if weights.stat().st_size != model.MODEL_BYTES:
        raise ValueError("invalid SWN2 size")
    reader = Reader(weights.read_bytes())
    items = prepare.checked_chips(role, streams / role)
    names = [f"{i:05d}.swp" for i in range(len(items))]
    if sorted(p.name for p in folder.iterdir()) != names:
        raise ValueError("wrong export contents")

    def read(i):
        packed = (folder / names[i]).read_bytes()
        return verify(reader, packed, items[i])

    results = [read(0)]
    with ThreadPoolExecutor(workers) as pool:
        for row in pool.map(read, range(1, len(items))):
            results.append(row)
            if len(results) % 540 == 0:
                print("verified", len(results), "/", len(items), flush=True)
    data = panel.encode(results, FIELDS)
    with output.open("xb") as f:
        f.write(data)
    print(output.name, hashlib.sha256(data).hexdigest(), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("role", choices=["validation", "test"])
    p.add_argument("streams", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    run(args.model, args.role, args.streams, args.folder, args.output, args.workers)


if __name__ == "__main__":
    main()

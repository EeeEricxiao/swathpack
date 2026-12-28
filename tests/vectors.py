"""Small, deterministic raw arrays for cross-language compatibility checks."""

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "vectors"


def patterns():
    y, x, b = np.indices((11, 13, 13), dtype=np.int64)
    a = 900 + (x + 13 * y + 7 * b) ** 2 % 137 + y + 2 * x + 50 * b
    a[0, 0, 0] = 0
    a[-1, -1, 12] = 65535
    for phase in range(4):
        image = a[:: -1 if phase & 2 else 1, :: -1 if phase & 1 else 1]
        yield f"phase{phase}", image.astype("<u2")
    y, x, b = np.indices((73, 67, 13), dtype=np.int64)
    # Four differently sized tiles, masks with high bits set and runs
    # crossing the boundary. Only exact duplicate lines may disappear.
    yield "corners", (30 + (y // 7) * 14 + (x // 6) ** 2 + b * 73).astype("<u2")
    yield "column", np.arange(13 * 37, dtype="<u2").reshape(37, 1, 13)
    yield "row", np.arange(13 * 23, dtype="<u2").reshape(1, 23, 13)
    i = np.arange(13 * 16, dtype=np.int64).reshape(4, 4, 13)
    yield "literal", (((i * 1737 + i * i * 6231) % 65521) ^ (i * 479)).astype("<u2")


def encode(exe, data, folder):
    h, w, _ = data.shape
    src, dst = folder / "raster.raw", folder / "coded.swp"
    src.write_bytes(data.tobytes())
    subprocess.run([exe, "raw", str(w), str(h), src, dst], check=True, capture_output=True)
    return dst.read_bytes()


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    for key, a in patterns():
        with tempfile.TemporaryDirectory() as folder:
            data = encode(os.environ["SWATH_CLI"], a, Path(folder))
            with (ROOT / f"{key}.swp").open("xb") as out:
                out.write(data)
            print(key, data[80 if key == "corners" else 44], len(data))

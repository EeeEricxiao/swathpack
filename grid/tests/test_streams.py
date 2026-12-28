"""Exercise the built CLI, reversible projection, reference reader and old archives."""

import hashlib
import json
import os
import struct
import subprocess
import zlib

import numpy as np
import pytest

from grid.research import export, lifting, records
from grid.research.reader import Reader


@pytest.fixture
def cli():
    value = os.environ.get("SWATHGRID_CLI")
    if not value:
        pytest.skip("set SWATHGRID_CLI to test the released executable")

    def run(*args, ok=True):
        r = subprocess.run([value, *map(str, args)], capture_output=True, timeout=40)
        assert (r.returncode == 0) == ok, (args, r.stdout, r.stderr)
        return r.stdout.decode()

    return run


@pytest.fixture(scope="module")
def reader():
    return Reader(export.FILES["full-53"].read_bytes())


def sample(h, w, pattern):
    y, x, b = np.indices((h, w, 13))
    pitch = np.array([6, 1, 1, 1, 2, 2, 2, 1, 6, 6, 2, 2, 2])
    u = (x + 1) // pitch
    v = (y + 3) // pitch
    if pattern == "extreme":
        return np.where((u + v) % 3, 65535, b).astype("<u2")
    if pattern == "flat":
        return np.broadcast_to(4 * (np.arange(13) + 16), (h, w, 13)).astype("<u2")
    if pattern == "noise":
        return np.random.default_rng(8745).integers(65536, size=(h, w, 13), dtype=np.uint16)
    return (4 * (u * 10 + v * 21 + b * 37 + (u * v) % 9 + 100)).astype("<u2")


@pytest.mark.parametrize(("h", "w"), [(1, 1), (1, 64), (64, 1), (51, 43), (64, 64)])
@pytest.mark.parametrize("case", ["extreme", "flat", "smooth", "noise"])
def test_side_and_projection_are_reversible(h, w, case):
    a = sample(h, w, case)
    for spectral in (False, True):
        header, stacks = lifting.transform(a, spectral)
        code = header.pack() + b"body"
        side, body = lifting.Side.read(code, (h, w), spectral)
        assert body == b"body" and side.pack() == header.pack()
        np.testing.assert_array_equal(a, lifting.restore(side, stacks, (h, w)))
        if spectral:
            np.testing.assert_array_equal(
                a, lifting.restore(side, [s.astype("<u2") for s in stacks], (h, w))
            )


@pytest.mark.parametrize(
    ("h", "w", "kind"),
    [
        (1, 1, "smooth"),
        (65, 1, "flat"),
        (1, 137, "extreme"),
        (91, 137, "smooth"),
        (64, 64, "extreme"),
        (64, 64, "noise"),
        (4, 8, "flat"),
    ],
)
def test_independent_decoding_and_rectangle(cli, reader, tmp_path, h, w, kind):
    a = sample(h, w, kind)
    src = tmp_path / "来源.raw"
    src.write_bytes(a.tobytes())
    dst = tmp_path / "图.swp"
    cli("--profile", "grid", "raw", w, h, src, dst)
    packed = dst.read_bytes()
    assert reader.unpack(packed) == src.read_bytes()
    info = json.loads(cli("info", dst))
    assert info["width"] == w and info["height"] == h
    assert int(info["model_crc32"], 16) == reader.identifier
    assert len(packed) == info["file_bytes"]
    x, y = max(0, w // 2 - 11), max(0, h // 2 - 3)
    crop = tmp_path / "window.raw"
    cli("crop", x, y, w - x, h - y, dst, crop)
    assert crop.read_bytes() == a[y:, x:].tobytes()
    cli("crop", 0, 0, 1, 1, dst, crop, ok=False)
    assert crop.read_bytes() == a[y:, x:].tobytes()
    with pytest.raises(ValueError, match="limit"):
        reader.unpack(packed, len(a.tobytes()) - 1)


def test_old_input_and_auto_output_are_compatible(cli, tmp_path):
    river = records.ROOT / "web" / "samples" / "river.swp"
    source = tmp_path / "river.tif"
    cli("unpack", river, source)
    old, grid, auto = (tmp_path / (p + ".swp") for p in ("original", "new", "auto"))
    cli("--profile", "eurosat", "pack", source, old)
    cli("--profile", "grid", "pack", source, grid)
    cli("pack", source, auto)
    assert old.read_bytes() == river.read_bytes()
    choices = [old.read_bytes(), grid.read_bytes()]
    assert auto.read_bytes() == min(choices, key=len)
    cli("--model", records.OLD, "check", old)
    cli("--model", records.OLD, "check", grid, ok=False)
    cli("--model", export.FILES["full-53"], "check", old, ok=False)
    cli("--profile", "auto", "check", auto, ok=False)
    cli("--profile", "x", "pack", source, tmp_path / "bad.swp", ok=False)
    assert not (tmp_path / "bad.swp").exists()


def test_right_shift_module_and_output_validation(cli, tmp_path, reader):
    a = sample(64, 64, "smooth")
    raw = tmp_path / "smooth.raw"
    dst = tmp_path / "smooth.swp"
    raw.write_bytes(a.tobytes())
    cli("raw", 64, 64, raw, dst)
    data = dst.read_bytes()
    assert data[44] == 0x92
    side, body = lifting.Side.read(data[44:], (64, 64), True)
    fitted, _ = lifting.transform(a)
    assert fitted.pack() == side.pack() and len(body) > 4
    restored = tmp_path / "out.raw"
    cli("--model", export.FILES["full-53"], "unpack", dst, restored)
    assert hashlib.sha256(restored.read_bytes()).digest() == hashlib.sha256(a.tobytes()).digest()
    assert reader.unpack(data) == a.tobytes()
    for position in (0, 8, 16, 28, 39, 44, len(data) - 1):
        z = bytearray(data)
        z[position] ^= 1
        with pytest.raises(ValueError):
            reader.unpack(bytes(z))
    # Exercise structural validation beneath both checksums.
    for position, masked in ((44, 0x80), (45, 255), (46, 128)):
        z = bytearray(data)
        z[position] = masked
        struct.pack_into("<I", z, 32, zlib.crc32(z[44:]))
        struct.pack_into("<I", z, 40, zlib.crc32(z[:40]))
        bad = tmp_path / "damaged.swp"
        bad.write_bytes(z)
        absent = tmp_path / "absent.raw"
        cli("unpack", bad, absent, ok=False)
        assert not absent.exists()
        with pytest.raises(ValueError):
            reader.unpack(bytes(z))


def test_all_exported_profile_ids_and_custom_spatial(cli, tmp_path):
    ids = records.model_ids()
    pixel = tmp_path / "a.raw"
    pixel.write_bytes(sample(41, 43, "smooth").tobytes())
    for name, path in export.FILES.items():
        coded = tmp_path / f"{name}.swp"
        cli("--model", path, "raw", 43, 41, pixel, coded)
        assert json.loads(cli("info", coded))["model_crc32"] == ids[name]
        cli("--model", path, "check", coded)
        assert Reader(path.read_bytes()).unpack(coded.read_bytes()) == pixel.read_bytes()
    with pytest.raises(ValueError, match="archive"):
        Reader(export.FILES["full-53"].read_bytes()).unpack(b"bad")

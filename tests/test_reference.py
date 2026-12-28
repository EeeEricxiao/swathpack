import json
import os
import struct
import subprocess
import zlib

import pytest

from research.reference import MODEL, Decoder, axis
from tests.vectors import ROOT, encode, patterns

CLI = os.environ.get("SWATH_CLI")
NEED_CLI = pytest.mark.skipif(not CLI, reason="set SWATH_CLI to run native checks")
CASES = list(patterns())


@pytest.fixture(scope="module")
def decoder():
    return Decoder(MODEL.read_bytes())


@pytest.mark.parametrize(("name", "pixels"), CASES)
def test_independent_reader(name, pixels, decoder):
    data = (ROOT / f"{name}.swp").read_bytes()
    assert decoder.unpack(data) == pixels.tobytes()
    if name.startswith("phase"):
        assert data[44] == 128 + int(name[-1])
    if name == "literal":
        assert data[44] == 0 and data[45:] == pixels.tobytes()
    if name == "corners":
        assert data[80] & 12 == 12
    with pytest.raises(ValueError, match="length"):
        decoder.unpack(data, limit=pixels.nbytes - 1)
    for k in {0, 1, 8, 12, 27, 28, 31, 41, 44, len(data) // 2, len(data) - 1}:
        with pytest.raises(ValueError):
            decoder.unpack(data[:k])
    for k in (0, 8, 17, 29, 42, 44, len(data) - 1):
        with pytest.raises(ValueError):
            decoder.unpack(data[:k] + bytes([data[k] ^ 128]) + data[k + 1 :])


@NEED_CLI
@pytest.mark.parametrize(("name", "pixels"), CASES)
def test_native_byte_stability(name, pixels, tmp_path):
    archive = ROOT / f"{name}.swp"
    payload = encode(CLI, pixels, tmp_path)
    assert payload == archive.read_bytes()
    plain = tmp_path / "restored.raw"
    subprocess.run([CLI, "unpack", archive, plain], check=True, capture_output=True)
    assert plain.read_bytes() == pixels.tobytes()


def test_malformed_tile(decoder):
    with pytest.raises(ValueError, match="model"):
        Decoder((MODEL.parents[1] / "study/weights/filters-37.swn").read_bytes()).unpack(
            (ROOT / "phase3.swp").read_bytes()
        )
    for mask in [1, 8, 9]:
        with pytest.raises(ValueError, match="mask"):
            axis(mask, 3)
    for data in [
        b"",
        b"\x00",
        b"\xf0",
        b"\x80",
        b"\x84",
        b"\x88" + bytes(9),
        b"\x8c" + bytes([1]) + bytes(16),
        b"\x80" + bytes(64),
    ]:
        with pytest.raises(ValueError):
            decoder.tile(data, 1, 1)
    data = (ROOT / "phase2.swp").read_bytes()
    with pytest.raises(ValueError, match="trailing"):
        decoder.unpack(data + b"\x88")
    # Check reconstruction even after a directory checksum has been updated.
    damaged = bytearray(data)
    damaged[36] ^= 1
    struct.pack_into("<I", damaged, 40, zlib.crc32(damaged[:40]))
    with pytest.raises(ValueError, match="decoded checksum"):
        decoder.unpack(bytes(damaged))


@NEED_CLI
def test_native_directory_and_independent_window(tmp_path):
    data = ROOT / "corners.swp"
    pixels = dict(CASES)["corners"]
    dest = tmp_path / "cut.raw"

    def run(*args, ok=True):
        result = subprocess.run([CLI, *args], capture_output=True)
        assert (result.returncode == 0) == ok
        return result.stdout

    info = json.loads(run("info", data))
    assert (info["columns"], info["rows"], info["file_bytes"]) == (2, 2, data.stat().st_size)
    run("check", data)
    run("crop", "59", "63", "8", "10", data, dest)
    assert dest.read_bytes() == pixels[63:, 59:].tobytes()
    run("unpack", data, dest, ok=False)
    assert dest.read_bytes() == pixels[63:, 59:].tobytes()
    broken = tmp_path / "invalid.swp"
    modified = bytearray(data.read_bytes())
    modified[-1] ^= 32
    broken.write_bytes(modified)
    # A local window validates only the intersecting tiles.
    run("info", broken)
    run("check", broken, ok=False)
    restored = tmp_path / "fail.raw"
    run("unpack", broken, restored, ok=False)
    run("crop", "64", "64", "1", "1", broken, restored, ok=False)
    assert not restored.exists()
    run("crop", "1", "1", "2", "3", broken, restored)
    assert restored.read_bytes() == pixels[1:4, 1:3].tobytes()


@NEED_CLI
def test_opaque_tiff_envelope(decoder, tmp_path):
    # IFD after pixels, unusual metadata prefix, trailing record.
    a = dict(CASES)["phase2"]
    offset = 36
    prefix = struct.pack("<2sHI13H2s", b"II", 42, offset + a.nbytes, *([16] * 13), b"\xfe\x80")
    tags = [
        (256, 4, 1, a.shape[1]),
        (257, 4, 1, a.shape[0]),
        (258, 3, 13, 8),
        (259, 3, 1, 1),
        (262, 3, 1, 1),
        (273, 4, 1, offset),
        (277, 3, 1, 13),
        (278, 4, 1, a.shape[0]),
        (279, 4, 1, a.nbytes),
    ]
    suffix = struct.pack("<H", len(tags)) + b"".join(struct.pack("<HHII", *v) for v in tags)
    data = prefix + a.tobytes() + suffix + b"\0\0\0\0tail\xff\xfe"
    src = tmp_path / "source.tif"
    dst = tmp_path / "packed.swp"
    src.write_bytes(data)
    subprocess.run([CLI, "pack", src, dst], capture_output=True, check=True)
    assert decoder.unpack(dst.read_bytes()) == data

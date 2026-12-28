"""Build, test and inspect one platform-specific release archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import stat
import struct
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.1.0"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def platform(data):
    if data.startswith(b"MZ"):
        at = struct.unpack_from("<I", data, 60)[0]
        if data[at : at + 4] != b"PE\0\0":
            raise ValueError("invalid Windows program")
        machine = struct.unpack_from("<H", data, at + 4)[0]
        return "windows-" + {0x8664: "x86_64", 0xAA64: "arm64"}[machine]
    if data.startswith(b"\x7fELF\x02\x01"):
        machine = struct.unpack_from("<H", data, 18)[0]
        return "linux-" + {62: "x86_64", 183: "arm64"}[machine]
    if data.startswith(b"\xcf\xfa\xed\xfe"):
        machine = struct.unpack_from("<I", data, 4)[0]
        return "macos-" + {0x1000007: "x86_64", 0x100000C: "arm64"}[machine]
    raise ValueError("expected a supported 64-bit program")


def metadata(executable):
    target = platform(executable)
    if (ROOT / "models/eurosat-v1.swn").read_bytes() not in executable:
        raise ValueError("missing built-in model")
    exe = "swathpack.exe" if target.startswith("windows-") else "swathpack"
    files = {exe: executable, "river.swp": (ROOT / "web/samples/river.swp").read_bytes()}
    for name in ("LICENSE", "USAGE.md", "web/Rust-LICENSE-MIT.txt", "web/EuroSAT-LICENSE.txt"):
        files[Path(name).name] = (ROOT / name).read_bytes()
    text = (ROOT / "NOTICE.md").read_text(encoding="utf-8")
    text = text.replace(
        "](web/samples/manifest.json)",
        f"](https://github.com/EeeEricxiao/swathpack/blob/v{VERSION}/web/samples/manifest.json)",
    )
    files["NOTICE.md"] = text.replace("](web/", "](").encode("utf-8")
    files["SHA256SUMS"] = "".join(f"{digest(files[k])}  {k}\n" for k in sorted(files)).encode(
        "ascii"
    )
    return exe, f"swathpack-{VERSION}-{target}.zip", files


def attributes(name):
    return (stat.S_IFREG | (0o755 if name in ("swathpack", "swathpack.exe") else 0o644)) << 16


def verify(path):
    """Read an archive without executing downloaded code or extracting paths."""
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if len(members) != 8 or any(info.file_size > 8 << 20 for info in members):
            raise ValueError("unexpected archive dimensions")
        names = archive.namelist()
        programs = [name for name in names if name in ("swathpack", "swathpack.exe")]
        if len(programs) != 1:
            raise ValueError("wrong executable count")
        binary = archive.read(programs[0])
        _, expected, contents = metadata(binary)
        if path.name != expected or names != sorted(contents):
            raise ValueError("wrong platform name or file inventory")
        for info in members:
            if (
                info.external_attr != attributes(info.filename)
                or archive.read(info) != contents[info.filename]
            ):
                raise ValueError("wrong contents or permissions")
    print(digest(path.read_bytes()), path.name, flush=True)


def exercise(folder, command):
    """Only for the executable just built on this host."""
    exe = folder / command
    exe.chmod(0o755)

    def run(*args, ok=True):
        result = subprocess.run([exe, *args], cwd=folder, capture_output=True, timeout=30)
        if (result.returncode == 0) != ok:
            raise RuntimeError(f"unexpected exit status for {args}: {result.stderr!r}")
        return result.stdout

    if run("--version").strip() != f"swathpack {VERSION}".encode():
        raise ValueError("wrong program version")
    meta = json.loads(run("info", "river.swp"))
    if (meta["width"], meta["height"], meta["bands"], meta["model_crc32"]) != (
        64,
        64,
        13,
        "78770928",
    ):
        raise ValueError("wrong example dimensions")
    run("check", "river.swp")
    run("unpack", "river.swp", "river.tif")
    original = (folder / "river.tif").read_bytes()
    record = json.loads((ROOT / "web/samples/manifest.json").read_bytes())["river"]
    if digest(original) != record["original_sha256"]:
        raise ValueError("reconstructed example differs from EuroSAT")
    run("pack", "river.tif", "again.swp")
    run("unpack", "again.swp", "river.tif", ok=False)
    if (
        digest((folder / "again.swp").read_bytes()) != record["packed_sha256"]
        or (folder / "river.tif").read_bytes() != original
    ):
        raise ValueError("unexpected packed bytes or overwritten source")
    run("crop", "12", "8", "20", "16", "river.swp", "crop.raw")
    expected = b"".join(
        original[748 + (64 * y + 12) * 26 : 748 + (64 * y + 32) * 26] for y in range(8, 24)
    )
    if (folder / "crop.raw").read_bytes() != expected:
        raise ValueError("crop differs from the source")


def build(path, out):
    out.mkdir(exist_ok=True, parents=True)
    cmd, name, files = metadata(path.read_bytes())
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        dest = root / name
        with zipfile.ZipFile(dest, "x") as archive:
            for filename, data in sorted(files.items()):
                item = zipfile.ZipInfo(filename, date_time=(2026, 1, 1, 0, 0, 0))
                item.create_system = 3
                item.external_attr = attributes(filename)
                archive.writestr(item, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        verify(dest)
        with zipfile.ZipFile(dest) as archive:
            for filename in files:
                (root / filename).write_bytes(archive.read(filename))
        exercise(root, cmd)
        with (out / name).open("xb") as target:
            target.write(dest.read_bytes())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--out", type=Path, default=Path("dist"))
    p.add_argument("--verify", action="store_true", help="inspect an existing archive only")
    a = p.parse_args()
    if a.verify:
        verify(a.path)
    else:
        build(a.path, a.out)


if __name__ == "__main__":
    main()

"""Verify EuroSAT's multilayer archive. Network access requires --download."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import os
import shutil
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(os.getenv("SWATH_DATA", "data"))
URL = "https://zenodo.org/api/records/7711810/files/EuroSAT_MS.zip/content"
SIZE = 2_065_402_329
PUBLISHED_MD5 = "091174add3c8e680a49244acf185b9f0"
SHA256 = "eb0cf47380b0ff0dba68726bcb9184f8b261efcbb818d3d2b00b557ab0835b33"
ARCHIVE = ROOT / "EuroSAT_MS.zip"
SEGMENT = 96 << 20


def verify(file: Path) -> str:
    if file.stat().st_size != SIZE:
        raise ValueError(f"expected {SIZE} bytes")
    upstream = hashlib.md5(usedforsecurity=False)  # Zenodo's published file checksum
    digest = hashlib.sha256()
    with file.open("rb") as source:
        while data := source.read(1 << 20):
            digest.update(data)
            upstream.update(data)
    if upstream.hexdigest() != PUBLISHED_MD5:
        raise ValueError("archive differs from the official Zenodo record")
    found = digest.hexdigest()
    if SHA256 and found != SHA256:
        raise ValueError("unexpected EuroSAT archive digest")
    return found


def fetch(part: Path, timeout: float = 120.0) -> None:
    """Resume only from a server-confirmed byte boundary."""
    if part.is_symlink():
        raise ValueError("expected an ordinary partial file")
    pos = part.stat().st_size if part.exists() else 0
    if pos > SIZE:
        raise ValueError("oversized partial file")
    start = time.monotonic()
    mark = pos
    while pos < SIZE:
        last = min(SIZE, pos + SEGMENT) - 1
        request = urllib.request.Request(
            URL,
            headers={
                "Range": f"bytes={pos}-{last}",
                "User-Agent": "SwathPack/0.1 (multispectral compression research)",
            },
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if response.status == 206:
                span = response.getheader("Content-Range", "")
                prefix = f"bytes {pos}-"
                suffix = f"/{SIZE}"
                if not span.startswith(prefix) or not span.endswith(suffix):
                    raise ValueError("wrong archive range")
                end = 1 + int(span[len(prefix) : -len(suffix)])
            elif response.status == 200 and not pos:
                end = SIZE
            else:
                raise ValueError("server did not honor the resume offset")
            if not pos < end <= SIZE:
                raise ValueError("invalid range size")
            with part.open("ab" if part.exists() else "xb") as out:
                if out.tell() != pos:
                    raise ValueError("partial file changed during download")
                while pos < end:
                    chunk = response.read(min(1 << 20, end - pos))
                    if not chunk:
                        raise OSError("early EOF, rerun with --download to resume")
                    out.write(chunk)
                    pos += len(chunk)
                    if pos - mark >= 64 << 20 or pos == SIZE:
                        elapsed = time.monotonic() - start
                        print(f"{pos / SIZE:.1%} of {SIZE} bytes ({elapsed:.1f} s)", flush=True)
                        mark = pos


def resume(part: Path, attempts: int = 6) -> None:
    """Bounded recovery after a transport interruption, never a range mismatch."""
    if attempts < 1:
        raise ValueError("need at least one attempt")
    for index in range(attempts):
        try:
            fetch(part)
            return
        except (
            urllib.error.URLError,
            ConnectionError,
            TimeoutError,
            http.client.IncompleteRead,
        ) as error:
            if isinstance(error, urllib.error.HTTPError) and error.code not in (
                408,
                500,
                502,
                503,
                504,
            ):
                raise
            if isinstance(getattr(error, "reason", None), ssl.SSLCertVerificationError):
                raise
            if index + 1 >= attempts:
                raise
            delay = 2 ** min(index + 1, 5)
            print(f"connection interrupted, retry in {delay}s", flush=True)
            time.sleep(delay)


def acquire(path: Path = ARCHIVE, *, download: bool = False) -> str:
    if path.exists() or not download:
        return verify(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if shutil.disk_usage(path.parent).free < SIZE - have:
        raise OSError("insufficient space for the archive")
    resume(part)
    digest = verify(part)
    # Windows rename refuses an existing destination. POSIX rename replaces it.
    if os.name == "nt":
        part.rename(path)
    else:
        os.link(part, path)
        part.unlink()
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    print(args.archive.name, acquire(args.archive, download=args.download))

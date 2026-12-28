"""Assemble a local-only HTML lab or check that every embedded input agrees."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "web"
OUTPUT = ROOT / "docs" / "index.html"
STUDY = ROOT / "study"
RECORDS = STUDY / "records"
GRID = ROOT / "grid/study"
DATA = re.compile(r'<script id="records" type="application/json">([^<]+)</script>')


def encode(blob):
    return base64.b64encode(blob).decode("ascii")


def read(p):
    return p.read_text(encoding="utf-8")


def samples():
    meta = json.loads(read(SOURCE / "samples/manifest.json"))
    with (STUDY / "regions.csv").open(encoding="ascii", newline="") as fd:
        lookup = {int(row["id"]): row for row in csv.DictReader(fd)}
    with (RECORDS / "validation.csv").open(encoding="ascii", newline="") as fd:
        sizes = {int(row["id"]): row for row in csv.DictReader(fd)}
    if set(meta) != {"river", "junction", "fields", "city"}:
        raise ValueError("unexpected examples")
    for name, info in meta.items():
        chip = lookup[info["id"]]
        wire = (SOURCE / "samples" / f"{name}.swp").read_bytes()
        if (
            chip["role"] != "validation"
            or Path(chip["member"]).name != info["name"]
            or chip["sha256"] != info["original_sha256"]
            or hashlib.sha256(wire).hexdigest() != info["packed_sha256"]
            or len(wire) != info["bytes"]
            or info["bytes"] != int(sizes[info["id"]]["full-37"])
        ):
            raise ValueError(f"example mismatch for {name}")
        info["content"] = encode(wire)
    large = json.loads(read(SOURCE / "samples/grid.json"))
    sites = [
        r
        for r in csv.DictReader(read(GRID / "sites.csv").splitlines())
        if r["role"] == "validation"
    ]
    if set(large) != {"ridges", "stripes"}:
        raise ValueError("unexpected large examples")
    for name, info in large.items():
        row = sites[info["position"]]
        wire = (SOURCE / "samples" / f"{name}.swp").read_bytes()
        if (
            row["id"] != info["source"]
            or info["name"] != f"{name}.tif"
            or info["window_xywh"] != [128, 128, 256, 256]
            or info["bytes"] != len(wire)
            or hashlib.sha256(wire).hexdigest() != info["packed_sha256"]
            or wire[8:12] != bytes.fromhex("0533066d")
        ):
            raise ValueError(f"invalid grid sample {name}")
        info["content"] = encode(wire)
    return {**large, **meta}


def grid_records():
    """Embed the arrays used by the file and location explorers, without Python dependencies."""
    logs = GRID / "records"
    results = json.loads(read(logs / "test-summary.json"))
    if (
        hashlib.sha256((logs / "test.csv").read_bytes()).hexdigest()
        != results["measurements_sha256"]
    ):
        raise ValueError("test and summary disagree")
    chips = []
    candidates = ("plain", "shift", "grid", "spectral")
    with (
        (logs / "test.csv").open(encoding="ascii", newline="") as fd,
        (logs / "test-joint-conformance.csv").open(encoding="ascii", newline="") as check,
    ):
        for i, (row, metadata) in enumerate(
            zip(csv.DictReader(fd), csv.DictReader(check), strict=True)
        ):
            site, chip = divmod(i, 36)
            if (site, chip) != (int(row["site"]), int(row["chip"])) or any(
                row[k] != metadata[k] for k in ("site", "chip", "sha256")
            ):
                raise ValueError("incorrect file pairing")
            coded = int(row["full-53_bytes"])
            ref = int(row["select_bytes"])
            options = [int(row[k + "_bytes"]) for k in candidates]
            selected = options.index(min(options))
            if (
                ref != 1 + options[selected]
                or candidates[selected] != row["selected"]
                or coded != int(metadata["bytes"])
            ):
                raise ValueError("incorrect control or neural byte count")
            chips.append([coded, ref, selected, int(metadata["medium"]), int(metadata["coarse"])])
    if len(chips) != 5400 or len(results["sites"]) != 150:
        raise ValueError("incomplete grid panel")
    for i, site in enumerate(results["sites"]):
        for j, key in enumerate(("full-53", "select")):
            if site["bytes"][key] != sum(a[j] for a in chips[i * 36 : i * 36 + 36]):
                raise ValueError("incorrect site total")
    results["chips"] = chips
    return results


def render(binary):
    if binary[:8] != b"\x00asm\x01\x00\x00\x00" or len(binary) > 1 << 20:
        raise ValueError("expected a small WebAssembly module")
    if any(s in binary.lower() for s in (b"c:\\", b"d:\\", b"/users/", b"/home/", b"\\users\\")):
        raise ValueError("a local path is embedded in the Wasm module")
    ids = re.findall(r'\bid="([^"]+)"', read(SOURCE / "index.html"))
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate element id in HTML template")
    payload = {
        "module": encode(binary),
        "evidence": json.loads(read(RECORDS / "test-summary.json")),
        "transfer": json.loads(read(RECORDS / "transfer-summary.json")),
        "grid": grid_records(),
        "diagnostic": json.loads(read(RECORDS / "diagnostic.json"))["cloudsen12"],
        "locations": [
            r["id"].split("__")[0]
            for r in csv.DictReader(read(RECORDS / "cloudsen12.csv").splitlines())
        ],
        "timing": json.loads(read(RECORDS / "timing-summary.json")),
        "samples": samples(),
    }
    replacements = {
        "CSS": read(SOURCE / "style.css"),
        "RECORDS": json.dumps(
            payload, ensure_ascii=True, separators=(",", ":"), allow_nan=False
        ).replace("<", "\\u003c"),
        "LICENSES": html.escape(
            read(ROOT / "LICENSE")
            + "\n\nEuroSAT\n"
            + read(SOURCE / "EuroSAT-LICENSE.txt")
            + "\n\nRust standard library · 1.91.1\n"
            + read(SOURCE / "Rust-LICENSE-MIT.txt")
        ),
        "WORKER": read(SOURCE / "codec.cjs") + "\n" + read(SOURCE / "worker.js"),
        "APP": read(SOURCE / "grid.js") + "\n" + read(SOURCE / "app.js"),
    }
    page = read(SOURCE / "index.html")
    for token, value in replacements.items():
        key = f"@@{token}@@"
        if page.count(key) != 1 or "</script" in value.lower():
            raise ValueError(f"invalid template value {token}")
        page = page.replace(key, value)
    if "@@" in page or re.search(
        r"(?:src|href)=['\"](?:https?:)?//", page.replace('href="https://', 'external="')
    ):
        raise ValueError("unexpected resource reference")
    return page.encode("utf-8")


def embedded(path=OUTPUT):
    values = DATA.findall(read(path))
    if len(values) != 1:
        raise ValueError("missing lab payload")
    return base64.b64decode(json.loads(values[0])["module"], validate=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wasm", type=Path, help="path to a freshly built swath_lab.wasm")
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--check", action="store_true")
    p.add_argument("--extract", type=Path, help="write the embedded wasm to a fresh file")
    a = p.parse_args()
    if a.wasm is None and not a.check:
        p.error("pass --wasm to build or --check to verify")
    binary = a.wasm.read_bytes() if a.wasm else embedded(a.output)
    result = render(binary)
    if a.check:
        if result != a.output.read_bytes():
            raise ValueError("lab differs from the template, records or Wasm")
    else:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_bytes(result)
    if a.extract:
        with a.extract.open("xb") as f:
            f.write(binary)
    print(len(result), "bytes, SHA-256", hashlib.sha256(result).hexdigest())


if __name__ == "__main__":
    main()

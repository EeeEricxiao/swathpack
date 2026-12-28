"""Check local documentation links and numeric claims against versioned records."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "study"
RECORDS = STUDY / "records"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return path.read_text(encoding="utf-8")


def document_links():
    pages = sorted([*ROOT.glob("*.md"), *STUDY.glob("*.md")])
    n = 0
    for page in pages:
        for link in re.findall(r"\]\(([^)]+)\)", read(page)):
            if link.startswith("https://"):
                continue
            target, _, fragment = unquote(link).partition("#")
            file = (page.parent / target).resolve() if target else page
            require(file.is_relative_to(ROOT) and file.exists(), f"{page.name} -> {link}")
            if fragment:
                headings = re.findall(r"^#+ (.+)$", read(file), re.MULTILINE)
                anchors = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings}
                require(fragment in anchors, f"{page.name} -> {link}")
            n += 1
    print(len(pages), "Markdown documents,", n, "local links")


def records(stem):
    return json.loads((RECORDS / f"{stem}.json").read_bytes())


def tables(holdout, external):
    body = read(STUDY / "results.md").replace("**", "")
    groups = {}
    key = None
    for line in body.splitlines():
        if not line.startswith("| "):
            key = None
            continue
        items = [x.strip() for x in line.strip("|").split("|")]
        if key is None:
            key = items[0]
            groups[key] = []
        elif not items[0].startswith("---"):
            groups[key].append(items)
    names = [
        "full-37",
        "lift-jxl",
        "trim-jxl",
        "jpegxl-vertical-9",
        "jpeg2k-native-5",
        "jpegls-vertical",
        "ccsds-hybrid-3-early",
        "ccsds-default",
        "delta-19",
        "bitshuffle-19",
        "lerc-vertical",
        "zstd-19",
    ]
    variants = [
        "linear-37",
        "filters-37",
        "scale-37",
        "location-37",
        "uncalibrated-37",
        "full-37",
        "full-83",
        "full-149",
    ]
    require(set(names + variants) == set(holdout["methods"]), "missing method")
    baseline = groups["EuroSAT test"].pop(0)
    original = holdout["original_bytes"]
    sample_count = holdout["files"] * holdout["samples_per_file"]
    require(
        baseline[1:3] == [f"{original:,}", f"{8 * original / sample_count:.3f}"],
        "original TIFF size",
    )
    for title, keys in [("EuroSAT test", names), ("Fixed-format variant", variants)]:
        for row, name in zip(groups[title], keys, strict=True):
            method = holdout["methods"][name]
            expected = [
                f"{method['bytes']:,}",
                f"{method['bits_per_sample']:.3f}",
                f"{method['saving']:.2%}" if "saving" in method else "—",
            ]
            require(row[1:] == expected, f"{name} should have {expected}, got {row[1:]}")
    for row, name in zip(
        groups["Profile"],
        sorted(external["overall"]["bytes"], key=external["overall"]["bytes"].get),
        strict=True,
    ):
        n = external["overall"]["bytes"][name]
        rate = external["bits_per_sample"][name]
        compare = external["comparisons"].get(name)
        wins = f"{compare['patches_smaller_equal_larger'][0]} / 50" if compare else "—"
        require(row[1:] == [f"{n:,}", f"{rate:.3f}", wins], f"external {name}: {row}")
    timings = records("timing-summary")
    for row in groups["One CPU worker"]:
        item = timings[row[0].lower()]
        expected = [
            f"{item['median_ms']:.2f} ms",
            f"{item['p95_ms']:.2f} ms",
            f"{item['MiB_per_second']:.2f}",
        ]
        require(row[1:] == expected, f"timing differs {row}")


def main():
    document_links()
    test = records("test-summary")
    secondary = records("transfer-summary")
    tables(test, secondary)
    matched = test["methods"][test["primary"]]
    ratio = (
        secondary["overall"]["bytes"]["full-37"]
        / secondary["overall"]["bytes"]["jpegxl-vertical-9"]
    )
    required = [
        f"{matched['saving']:.2%}",
        f"{test['methods']['jpegxl-vertical-9']['saving']:.2%}",
        f"{test['methods']['filters-37']['saving']:.2%}",
        f"{test['saving_charged_once_vs_lift_jxl']:.2%}",
        f"{ratio:.2f}",
        f"{test['mean_single_file_with_model']:,.0f}",
        f"{test['mean_single_lift_jxl_with_bank']:,.0f}",
        f"{test['files']:,}",
        f"{test['methods']['full-37']['bits_per_sample']:.3f}",
        *(f"{x * 100:.2f}" for x in matched["cell_percentiles_95"]),
    ]
    for name in ("README.md", "README.zh-CN.md", "study/results.md"):
        body = read(ROOT / name)
        for number in required:
            require(number in body, f"{name} lacks {number}")
    model = (ROOT / "models/eurosat-v1.swn").read_bytes()
    require(hashlib.sha256(model).hexdigest() in read(ROOT / "FORMAT.md"), "model digest")
    sample = json.loads((ROOT / "web/samples/manifest.json").read_bytes())["river"]
    require(sample["original_sha256"] in read(ROOT / "USAGE.md"), "example digest")
    print(
        "All 19 EuroSAT profiles, 6 external profiles, timing and shared headline figures checked"
    )


if __name__ == "__main__":
    main()

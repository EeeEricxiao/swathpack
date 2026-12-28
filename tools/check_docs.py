"""Check local documentation links and numeric claims against versioned records."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import statistics
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "study"
RECORDS = STUDY / "records"
GRID = ROOT / "grid/study"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return path.read_text(encoding="utf-8")


def document_links():
    pages = sorted(p for folder in (ROOT, STUDY, GRID.parent, GRID) for p in folder.glob("*.md"))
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


def markdown_tables(body):
    body = body.replace("**", "")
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
    return groups


def tables(holdout, external):
    groups = markdown_tables(read(STUDY / "results.md"))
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


def grid_rows(name):
    with (GRID / f"records/test-{name}.csv").open("r", encoding="ascii", newline="") as f:
        return list(csv.DictReader(f))


def grid_timings(groups, body, count):
    visits = grid_rows("scenes")
    full = [v for v in visits if v["window"] == v["pass"] == "0"]

    def median(rows, field, unit=1e6):
        return f"{statistics.median(int(v[field + '_ns']) for v in rows) / unit:.2f}"

    require(len(full) == 25 and len(visits) == 500, "incomplete scene records")
    for field in ("encode", "full", "open"):
        unit = 1e3 if field == "open" else 1e6
        suffix = " µs" if field == "open" else " ms"
        require(median(full, field, unit) + suffix in body, f"scene {field}")
    require(f"{sum(int(r['bytes']) for r in full):,}" in body, "scene archive total")
    for i, row in enumerate(groups["Top-left pixel"]):
        current = [v for v in visits if int(v["window"]) == i]
        first = [v for v in current if v["pass"] == "0"]
        require(len(current) == 125 and len(first) == 25, f"scenes at {i}")
        v = first[0]
        expected = [
            f"({v['x']}, {v['y']})",
            f"{v['width']} × {v['width']}",
            v["tiles"],
            f"{sum(int(r['tile_bytes']) for r in first):,}",
            median(current, "window") + " ms",
        ]
        require(row == expected, f"window {i} differs {row}")
    require(len(groups["Top-left pixel"]) == 4, "missing window measurements")
    times = grid_rows("times")
    require(len(times) == count, "incomplete timings")
    for key in ("full-53", "select"):
        for op in ("encode", "decode"):
            value = median(times, key + "_" + op)
            require(f"{value} ms" in body, f"{key} {op} timing differs")


def grid_tables():
    test = json.loads((GRID / "records/test-summary.json").read_bytes())
    body = read(GRID / "results.md")
    groups = markdown_tables(body)
    lead, other = test["lead"], test["primary"]
    legacy = "eurosat-v1"
    metrics = test["metrics"]
    panels = test["panels"]
    for row, (name, m) in zip(groups["Profile"], metrics.items(), strict=True):
        expected = [
            f"`{name}`",
            f"{m['bytes']:,}",
            f"{m['bits_per_sample']:.3f}",
            "—" if name == lead else f"{m['saving_by_lead']:.2%}",
            " / ".join(map(str, m["file_wins_ties_losses"])),
            " / ".join(map(str, m["site_wins_ties_losses"])),
        ]
        require(row == expected, f"Grid {name} differs {row}")
    for row, (name, p) in zip(groups["Scope"], panels.items(), strict=True):
        expected = [
            f"`{name}`",
            str(p["sites"]),
            f"{p['bytes'][lead]:,}",
            f"{p['bytes'][other]:,}",
            f"{p['saving']:.2%}",
            " – ".join(f"{f:.2%}" for f in p["interval"]),
        ]
        require(row == expected, f"stratum {name} differs {row}")
    grid_timings(groups, body, test["files"])

    model = (ROOT / "grid/models/cloudsen12-v2.swn").read_bytes()
    fmt = read(ROOT / "grid/FORMAT.md")
    require(hashlib.sha256(model).hexdigest() in fmt, "SWN2 digest")
    require(f"{int.from_bytes(model[-4:], 'little'):08x}" in fmt, "SWN2 ID")
    sample = json.loads((ROOT / "web/samples/grid.json").read_bytes())["ridges"]
    require(sample["original_sha256"] in read(ROOT / "USAGE.md"), "Grid example digest")
    require(f"{sample['bytes']:,}" in read(ROOT / "USAGE.md"), "Grid example length")

    cost, auto = test["model_cost"], test["two_profile_auto"]
    gain = metrics[other]["bytes"] - metrics[lead]["bytes"]
    model_pair = len(model) + (ROOT / "models/eurosat-v1.swn").stat().st_size
    require(cost["bytes"] == len(model) and auto["two_models_bytes"] == model_pair, "model costs")
    require(metrics[legacy]["file_wins_ties_losses"] == [test["files"], 0, 0], "auto choices")
    for n in (len(model), model_pair):
        threshold = n * test["files"] // gain + 1
        require(f"{threshold} files" in body, "model crossover")
        require(f"{(gain - n) / metrics[other]['bytes']:.2%}" in body, "charged saving")
    required = [
        f"{test['files']:,}",
        f"{metrics[lead]['bits_per_sample']:.3f}",
        f"{metrics[lead]['bytes']:,}",
        f"{metrics[other]['bytes']:,}",
        f"{metrics[other]['saving_by_lead']:.2%}",
        f"{metrics['median-53']['saving_by_lead']:.2%}",
        f"{metrics['spatial-53']['saving_by_lead']:.2%}",
        f"{panels['unseen_zones']['saving']:.2%}",
        f"{cost['bytes']:,}",
        f"{cost['charged_once_saving']:.2%}",
        *(f"{x * 100:.2f}" for x in panels["all"]["interval"]),
    ]
    for name in ("README.md", "README.zh-CN.md", "grid/study/results.md"):
        text = read(ROOT / name)
        for number in required:
            require(number in text, f"{name} lacks {number}")
    print(
        "Checked both model costs, 18 Grid profiles, 13 geographic and cover summaries, and windows"
    )


def main():
    document_links()
    grid_tables()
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

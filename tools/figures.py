"""Generate deterministic, self-contained SVGs from recorded results."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

STUDY = Path(__file__).resolve().parents[1] / "study"
OUT = STUDY / "figures"
GREEN = "#cefa80"
MINT = "#79d9cf"
ORANGE = "#ffb077"
MUTED = "#a9bdbd"
LIGHT = "#edf5ec"
GRID = "#364748"
INK = "#101617"
LEAD = "full-37"
BASE = "lift-jxl"
JXL = "jpegxl-vertical-9"


def record(name):
    return json.loads((STUDY / "records" / f"{name}.json").read_bytes())


class Figure:
    def __init__(self, height, title, subtitle):
        self.items = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 {height}" width="1080" height="{height}" role="img" aria-labelledby="t d">',
            f'<title id="t">{html.escape(title)}</title><desc id="d">{html.escape(subtitle)}</desc>',
            "<style>text{font-family:Arial,Helvetica,sans-serif} .num{font-family:Consolas,Menlo,monospace}</style>",
        ]
        self.box(0, 0, 1080, height, INK, 18)
        self.text(35, 49, title, 30, weight=700)
        self.text(36, 81, subtitle, 18, MUTED)

    def box(self, x, y, w, h, color, r=0):
        self.items.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{color}" rx="{r}"/>'
        )

    def circle(self, x, y, r, fill, stroke="none"):
        self.items.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="2"/>'
        )

    def text(self, x, y, value, size=16, color=LIGHT, *, align="start", weight=400, num=False):
        family = ' class="num"' if num else ""
        self.items.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" font-weight="{weight}" text-anchor="{align}" fill="{color}"{family}>{html.escape(str(value))}</text>'
        )

    def line(self, x, y, u, v, color=GRID, *, width=1, dash="none"):
        self.items.append(
            f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{u:.2f}" y2="{v:.2f}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>'
        )

    def finish(self):
        data = "\n".join(self.items + ["</svg>", ""]).encode("utf-8")
        ElementTree.fromstring(data)
        return data


def rates():
    primary = record("test-summary")
    followup = record("transfer-summary")
    fig = Figure(
        482,
        "What changes on a second image source?",
        "Bits per spectral sample, including file overhead. Shorter bars mean smaller files. Both panels start at zero.",
    )
    widths = 314
    panels = [
        (
            242,
            "EuroSAT MS",
            "5,139 complete TIFFs",
            {k: v["bits_per_sample"] for k, v in primary["methods"].items()},
            GREEN,
        ),
        (654, "CloudSEN12", "1,800 derived TIFFs", followup["bits_per_sample"], ORANGE),
    ]
    methods = [
        (LEAD, "SwathPack"),
        (JXL, "JPEG XL"),
        (BASE, "Lifting + JPEG XL"),
        ("ccsds-hybrid-3-early", "CCSDS 123 · tuned"),
        ("filters-37", "No neural network"),
    ]
    for x, title, scope, data, highlight in panels:
        fig.text(x, 134, title, 23, highlight, weight=700)
        fig.text(x, 161, scope, 17, MUTED)
        for k in range(0, 13, 3):
            u = x + widths * k / 12
            fig.line(u, 182, u, 402)
            fig.text(u, 426, k, 16, MUTED, align="middle", num=True)
        for i, (key, label) in enumerate(methods):
            y = 201 + 45 * i
            color = {LEAD: highlight, JXL: MINT}.get(key, "#72898c")
            if x == 242:
                fig.text(36, y + 6, label, 19, weight=700 if i == 0 else 400)
            rate = data[key]
            fig.box(x, y - 8, widths * rate / 12, 16, color, 4)
            fig.text(
                x + 382,
                y + 6,
                f"{rate:.3f}",
                17,
                color if key in (LEAD, JXL) else LIGHT,
                num=True,
                align="end",
                weight=700 if i == 0 else 400,
            )
    fig.line(35, 443, 1045, 443)
    fig.text(
        35,
        468,
        "The same model and tuned profiles were used for both sources. Shared model parameters are excluded.",
        17,
        MUTED,
    )
    return fig.finish()


def geography():
    counts = Counter()
    with (STUDY / "regions.csv").open(encoding="ascii", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["role"] in ("train", "validation", "test"):
                counts[(int(row["cell_x"]), int(row["cell_y"]), row["role"])] += 1
    test = record("test-summary")
    fig = Figure(
        672,
        "A geographic split with uneven cell sizes",
        "Each square spans 3° longitude by 2° latitude. Empty cells contain no retained images. The grid is angular.",
    )
    colors = {"train": "#89999e", "validation": MINT, "test": GREEN}
    for i, (key, color) in enumerate(colors.items()):
        x = 36 + 138 * i
        fig.box(x, 114, 14, 14, color, 2)
        n = sum(1 for _, _, v in counts if v == key)
        fig.text(x + 20, 127, f"{key.title()} · {n}", 16, color)
    # Keep the bin indices visible for direct lookup in the CSV and online lab.
    for ix in range(53, 72):
        x = 66 + (ix - 53) * 22
        if (ix - 53) % 3 == 0:
            fig.text(x + 9, 599, ix, 15, MUTED, align="middle", num=True)
        for iy in range(59, 78):
            y = 158 + (77 - iy) * 22
            if ix == 53 and (iy - 59) % 3 == 0:
                fig.text(55, y + 14, iy, 15, MUTED, align="end", num=True)
            used = [key for key in colors if counts[ix, iy, key]]
            if len(used) > 1:
                raise ValueError("cell has multiple roles")
            fig.box(x, y, 19, 19, colors[used[0]] if used else "#1d292b", 2)
    fig.text(68, 635, "Cell indices from study/regions.csv", 16, MUTED)
    fig.line(509, 112, 509, 640)
    fig.text(537, 128, "Savings against lifting + JPEG XL", 20, weight=700)
    fig.text(537, 155, "One point per test cell, sorted by saving", 16, MUTED)
    rows = []
    for name, row in test["cells"].items():
        size = row["bytes"]
        savings = 100 * (1 - size[LEAD] / size[BASE])
        rows.append((savings, name, row["count"]))
    rows.sort(reverse=True)

    def xpos(value):
        return 625 + (value - 12) * 98

    for tick in (12, 13, 14, 15, 16):
        x = xpos(tick)
        fig.line(x, 185, x, 580)
        fig.text(x, 604, f"{tick}%", 15, MUTED, align="middle", num=True)
    line = xpos(test["methods"][BASE]["saving"] * 100)
    fig.line(line, 178, line, 581, ORANGE, dash="5 4", width=2)
    for i, (value, name, n) in enumerate(rows):
        y = 190 + 15.1 * i
        x = xpos(value)
        fig.line(613, y, x, y, "#42574e")
        fig.text(537, y + 4, name, 13, LIGHT if n >= 1000 else MUTED, num=True)
        fig.circle(x, y, 3 + 4 * math.sqrt(n / 1265), GREEN, INK)
    fig.text(538, 635, "Larger dots indicate more files.", 16, MUTED)
    fig.text(1044, 635, f"Pooled   {test['methods'][BASE]['saving']:.2%}", 16, ORANGE, align="end")
    return fig.finish()


def training():
    fig = Figure(
        722,
        "Quantization-aware training across three fits",
        "Integer validation loss in bits per event. Each plot uses its own vertical scale. Ring markers show selected checkpoints.",
    )
    runs = [
        (seed, color, record(f"fit-{seed}")["fits"])
        for seed, color in [(37, GREEN), (83, MINT), (149, ORANGE)]
    ]
    for i, (seed, color, _) in enumerate(runs):
        x = 37 + i * 140
        fig.line(x, 118, x + 28, 118, color, width=3)
        fig.text(x + 37, 123, f"Seed {seed}", 16)
    fig.text(1046, 123, "First point after 1,024 floating-point updates", 16, MUTED, align="end")
    for j, title in enumerate(
        ["Coarse grid", "Smooth bands", "Full-resolution bands", "Interpolated detail"]
    ):
        x = 104 + (j % 2) * 513
        y = 201 + (j // 2) * 261
        fig.text(x - 64, y - 25, title, 21, weight=700)
        series = [(color, run[j]) for _, color, run in runs]
        points = [p["validation"] for _, run in series for p in run["curve"]]
        lo, hi = math.floor(100 * min(points)) / 100, math.ceil(100 * max(points)) / 100

        def ycoord(value, hi=hi, lo=lo, y=y):
            return y + 160 * (hi - value) / (hi - lo)

        for value in (lo, (lo + hi) * 0.5, hi):
            pos = ycoord(value)
            fig.line(x, pos, x + 411, pos)
            fig.text(x - 11, pos + 5, f"{value:.3f}", 15, MUTED, num=True, align="end")
        for i in range(0, 13, 3):
            fig.text(
                x + 411 * i / 12,
                y + 185,
                f"{(i + 1) * 1024:,}",
                15,
                MUTED,
                num=True,
                align="middle",
            )
        for color, run in series[::-1]:
            line = []
            for p in run["curve"]:
                u = x + 411 * (p["step"] / 1024 - 1) / 12
                v = ycoord(p["validation"])
                line.append((u, v))
            for k, ((u, v), (a, b)) in enumerate(zip(line[:-1], line[1:], strict=True)):
                fig.line(u, v, a, b, color, width=2.6, dash="4 4" if k == 0 else "none")
            u, v = line[run["best_step"] // 1024 - 1]
            fig.circle(u, v, 5, INK, color)
    fig.text(539, 696, "Updates per network", 18, LIGHT, align="middle")
    return fig.finish()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    for draw in (rates, geography, training):
        path = OUT / (draw.__name__ + ".svg")
        raw = draw()
        if args.check:
            if path.read_bytes() != raw:
                raise ValueError(f"outdated figure {path.name}")
        else:
            OUT.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        print(path.name, len(raw))


if __name__ == "__main__":
    main()

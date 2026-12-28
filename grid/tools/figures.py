"""Build and check the figures in the Grid report from recorded bytes."""

from __future__ import annotations

import argparse
import json

from grid.research import images, panel, records, scenes
from grid.tools import revisit
from tools.figures import GREEN, GRID, INK, LIGHT, MINT, MUTED, ORANGE, Figure, record

OUT = panel.STUDY / "figures"
ZONE = {"AF": "Africa", "AS": "Asia", "NA": "North America", "OC": "Oceania", "SA": "South America"}
BLUE = "#8ab9ff"


def summary():
    return json.loads((images.RECORDS / "test-summary.json").read_bytes())


def profiles():
    grid = summary()
    first, second = revisit.run("eurosat"), revisit.run("transfer")
    panels = (
        (
            "EuroSAT MS",
            first,
            record("test-summary")["methods"]["lift-jxl"]["bytes"],
            "Lifting + JPEG XL",
        ),
        (
            "CloudSEN12 · first 50",
            second,
            record("transfer-summary")["overall"]["bytes"]["jpegxl-vertical-9"],
            "16-bit JPEG XL",
        ),
        (
            "CloudSEN12 · new 150",
            {
                "files": grid["files"],
                "grid": grid["metrics"]["full-53"]["bytes"],
                "eurosat": grid["metrics"]["eurosat-v1"]["bytes"],
            },
            grid["metrics"]["select"]["bytes"],
            "JPEG XL · best of four",
        ),
    )
    f = Figure(
        584,
        "Which predictor fits the source?",
        "Bits per band sample including file overhead. Both neural profiles assume a shared model.",
    )
    origin, step = 485, 63
    for mark in range(0, 9, 2):
        x = origin + mark * step
        f.text(x, 127, mark, 15, MUTED, align="middle", num=True)
        f.line(x, 139, x, 498)
    f.text(36, 126, "DATASET", 14, MUTED, weight=700)
    f.text(253, 126, "FILE CODER", 14, MUTED, weight=700)
    for i, (title, info, ref, label) in enumerate(panels):
        y = 160 + i * 126
        f.text(36, y + 7, title, 18, LIGHT, weight=700)
        f.text(36, y + 37, f"{info['files']:,} files", 16, MUTED)
        f.text(
            36,
            y + 66,
            "Grid post hoc" if i < 2 else "Grid held out",
            16,
            ORANGE if i < 2 else GREEN,
        )
        for j, (name, n, color) in enumerate(
            (
                ("EuroSAT profile", info["eurosat"], BLUE),
                ("Grid profile", info["grid"], GREEN),
                (label, ref, MINT),
            )
        ):
            baseline = y + j * 30
            rate = 8 * n / (info["files"] * records.SAMPLES)
            x = origin + rate * step
            f.text(253, baseline + 6, name, 17, color)
            f.box(origin, baseline - 7, x - origin, 14, color, 3)
            f.text(x + 10, baseline + 6, f"{rate:.3f}", 16, color, num=True)
        if i < 2:
            f.line(36, y + 94, 1044, y + 94)
    f.line(36, 508, 1044, 508)
    f.text(
        36,
        537,
        "The first two rows reuse known files. The final row uses a locked 2020 panel after fitting on 2019 data.",
        17,
    )
    f.text(
        36,
        563,
        "Compare within rows. Input preparation and JPEG XL controls differ across the three studies.",
        16,
        MUTED,
    )
    return f.finish()


def locations():
    data = summary()
    overall = data["panels"]["all"]
    f = Figure(
        600,
        "Every site saved bytes. Ten individual files grew.",
        "Saving vs four-way JPEG XL. One dot per 36-file site. Large markers pool all 30 locations in a zone.",
    )
    base, dx = 213, 53

    def x(v):
        return base + v * 100 * dx

    for i in range(0, 15, 2):
        pos = base + i * dx
        f.text(pos, 130, f"{i}%", 15, MUTED, align="middle", num=True)
        f.line(pos, 143, pos, 465, GRID)
    f.text(36, 130, "2020 PANEL", 14, MUTED, weight=700)
    f.text(1045, 130, "POOLED", 14, MUTED, align="end", weight=700)
    f.line(x(overall["saving"]), 143, x(overall["saving"]), 465, GREEN, dash="5 5", width=1.6)
    for i, (code, title) in enumerate(ZONE.items()):
        points = sorted([v["saving"] for v in data["sites"] if v["zone"] == code])
        center = data["panels"]["zone_" + code]["saving"]
        y = 179 + i * 62
        color = MINT if i < 3 else BLUE
        f.text(36, y + 6, title, 19, color)
        f.text(1045, y + 6, f"{center:.2%}", 18, LIGHT, align="end", num=True)
        f.line(x(min(points)), y, x(max(points)), y, color, width=1.2)
        # Offset nearby observations perpendicular to the rate axis.
        coords = []
        for point in points:
            px = x(point)
            for off in (0, 7, -7, 14, -14, 21, -21, 28, -28):
                if (px - x(center)) ** 2 + off**2 < 12.5**2:
                    continue
                if all((px - a) ** 2 + (off - b) ** 2 >= 6.9**2 for a, b in coords):
                    coords.append((px, off))
                    f.circle(px, y + off, 3.1, color)
                    break
            else:
                raise ValueError("site markers overlap")
        f.circle(x(center), y, 7.7, INK, color)
        f.circle(x(center), y, 3.8, LIGHT)
    f.line(36, 489, 1045, 489)
    f.text(36, 522, "Overall saving", 18, MUTED)
    f.text(36, 564, f"{overall['saving']:.2%}", 31, GREEN, weight=700)
    f.text(243, 522, "95% paired interval", 18, MUTED)
    f.text(243, 561, " – ".join(f"{v:.2%}" for v in overall["interval"]), 23, LIGHT, weight=700)
    f.text(572, 522, "Training and validation zones", 17, MINT)
    f.text(572, 558, "Zones absent from both", 17, BLUE)
    for i, key in enumerate(("seen_zones", "unseen_zones")):
        p = data["panels"][key]
        f.text(
            1045,
            522 + 36 * i,
            f"{p['sites']} sites · {p['saving']:.2%}",
            17,
            LIGHT,
            align="end",
            num=True,
        )
    return f.finish()


def windows():
    stat = scenes.analyze("test", (images.RECORDS / "test-scenes.csv").read_bytes())
    f = Figure(
        524,
        "How far does a window reach across tile boundaries?",
        "25 full 512 × 512 scenes. Each window was decoded five times in memory on one CPU thread.",
    )
    cell = 25
    y = 151
    for i, r in enumerate(stat["windows"]):
        x = 46 + i * 261
        side = r["width"]
        start = r["x"]
        center = x + cell * 4
        f.text(
            center,
            124,
            f"{side} × {side} at ({start}, {start})",
            16,
            LIGHT,
            align="middle",
            num=True,
        )
        touched = 0
        for row in range(8):
            for col in range(8):
                inside = all(j * 64 < start + side and (j + 1) * 64 > start for j in (col, row))
                touched += inside
                f.box(
                    x + col * cell, y + row * cell, cell - 2, cell - 2, MINT if inside else GRID, 2
                )
        if start != r["y"] or touched != r["tiles"]:
            raise ValueError("unexpected square window")
        px = x + start * cell / 64
        py = y + start * cell / 64
        size = side * cell / 64
        f.box(px - 1.6, py - 1.6, size + 3.2, size + 3.2, INK, 1)
        f.box(px, py, size, size, GREEN, 1)
        for k in range(1, 8):
            offset = k * cell
            if px < x + offset < px + size:
                f.line(x + offset, py, x + offset, py + size, "#658249")
                f.line(px, y + offset, px + size, y + offset, "#658249")
        f.text(
            center, 386, f"{touched} tile" + ("s" if touched != 1 else ""), 18, MINT, align="middle"
        )
        f.text(center, 425, f"{r['median_ns'] / 1e6:.2f} ms", 28, LIGHT, align="middle", weight=700)
    f.line(36, 454, 1044, 454)
    f.box(37, 481, 14, 14, GREEN, 2)
    f.text(62, 494, "Requested window", 17)
    f.box(269, 481, 14, 14, MINT, 2)
    f.text(294, 494, "Tiles decoded", 17)
    f.text(
        1044,
        494,
        f"Median full decode   {stat['median_ns']['full'] / 1e6:.2f} ms   ·   File I/O excluded",
        17,
        MUTED,
        align="end",
    )
    return f.finish()


def training():
    names = ["Green", "Blue and red", "NIR and red edge", "Other bands"]

    def runs(stem):
        return json.loads((images.RECORDS / f"fit-{stem}.json").read_bytes())["fits"]

    a, b = runs("joint-53"), runs("spatial-53")
    f = Figure(
        482,
        "Where do earlier bands help?",
        "Validation surrogate in bits per retained event. Best quantized checkpoint per expert, seed 53.",
    )
    origin = 300
    unit = 268

    def at(n):
        return origin + (n - 4) * unit

    for i in range(5):
        x = at(4 + i / 2)
        f.text(x, 133, f"{4 + i / 2:.1f}", 15, MUTED, num=True, align="middle")
        f.line(x, 143, x, 366)
    f.text(36, 133, "PREDICTION GROUP", 14, MUTED, weight=700)
    f.text(1044, 133, "DIFFERENCE", 14, MUTED, weight=700, align="end")
    for i, (left, right) in enumerate(zip(a, b, strict=True)):
        y = 171 + i * 55
        v, w = left["best_validation"], right["best_validation"]
        f.text(36, y + 6, names[i], 19)
        f.text(1044, y + 6, f"{w - v:.3f}", 18, MUTED, align="end", num=True)
        f.line(at(v), y, at(w), y, MUTED, width=2)
        f.circle(at(w), y, 9, BLUE)
        f.circle(at(v), y, 5.8, GREEN, INK)
        f.text(at(v) - 16, y + 6, f"{v:.3f}", 17, GREEN, align="end", num=True)
        f.text(at(w) + 16, y + 6, f"{w:.3f}", 17, BLUE, num=True)
    f.line(36, 382, 1044, 382)
    f.circle(44, 410, 6, GREEN)
    f.text(60, 416, "Spectral + spatial", 17)
    f.circle(282, 410, 7, BLUE)
    f.text(301, 416, "Spatial only", 17)
    f.text(
        1045, 416, "Green is decoded first. Both fits see the same inputs.", 17, MUTED, align="end"
    )
    f.text(
        36,
        455,
        "Each network was fitted separately. File rates also account for copied samples and all side information.",
        17,
        MUTED,
    )
    return f.finish()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if not args.check:
        OUT.mkdir(exist_ok=True)
    for make in (profiles, locations, windows, training):
        path = OUT / (make.__name__ + ".svg")
        data = make()
        if args.check:
            if path.read_bytes() != data:
                raise ValueError(f"stale figure {path.name}")
        else:
            path.write_bytes(data)
        print(path.name, records.sha(data))


if __name__ == "__main__":
    main()

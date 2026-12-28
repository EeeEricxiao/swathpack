"""Refit Grid from verified train and validation streams, without opening test pixels.

By default fit joint-53 and its controls. With --all, also run the two new
seeds, a spatial-only baseline and a fresh repetition of the lead. Completed
stages are checked before reuse. --exact requires the published model bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from grid.research import export, images, lock, model, records

DRAW = {"train": (2, 53319), "validation": (3, 88731)}
ALL = (*export.RUNS, "joint-53-repeat")


def info(name):
    if name not in ALL:
        raise ValueError("unknown training run")
    return json.loads((images.RECORDS / f"fit-{name.removesuffix('-repeat')}.json").read_bytes())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def feature_specs(mode, role):
    if role not in DRAW or mode not in ("joint", "spatial"):
        raise ValueError("unexpected extraction target")
    for i, row in enumerate(info(mode + "-53")["fits"]):
        yield f"{i}.bin", row[role + "_rows"] * model.RECORD.itemsize, row[role + "_sha256"]


def check_features(folder, mode, role):
    spec = list(feature_specs(mode, role))
    if sorted(path.name for path in folder.iterdir()) != [name for name, _, _ in spec]:
        raise ValueError("wrong feature inventory")
    for name, size, expected in spec:
        path = folder / name
        if path.stat().st_size != size or digest(path) != expected:
            raise ValueError(f"incorrect extracted data in {path}")


def stage(path, create, check):
    """A failed stage never becomes a reusable partial result."""
    if path.exists():
        check(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        fresh = Path(tmp) / "result"
        create(fresh)
        check(fresh)
        if path.exists():
            raise FileExistsError(path)
        fresh.rename(path)


def extract(tool, streams, features, mode, role):
    shift, seed = DRAW[role]

    def create(out):
        subprocess.run(
            [tool, "rows", streams / role / "pixels.raw", out, str(shift), str(seed), mode],
            check=True,
        )

    stage(features / f"{mode}-{role}", create, lambda path: check_features(path, mode, role))
    print("Verified four streams", mode, role, flush=True)


def python(module, *args):
    subprocess.run([sys.executable, "-u", "-m", "grid.research." + module, *args], check=True)


def check_fit(path, name, device):
    original = info(name)
    data = (path / "train.json").read_bytes()
    fit = json.loads(data)
    weights = (path / "uncalibrated.swn").read_bytes()
    spectral, nets, _ = model.parse(weights)
    if (
        fit["format"] != 2
        or fit["transform"] != original["transform"]
        or fit["plan"] != original["plan"]
        or fit["capture"] != (device == "cuda")
        or (fit["environment"]["device"] == "cpu") != (device == "cpu")
        or spectral != (original["transform"] == "joint")
        or fit["uncalibrated_sha256"] != records.sha(weights)
    ):
        raise ValueError(f"unexpected fit in {path}")
    keys = (
        "group",
        "seed",
        "train_sha256",
        "validation_sha256",
        "validation_indices_sha256",
        "train_rows",
        "validation_rows",
        "validation_sample",
        "updates",
    )
    for net, report, expected in zip(nets, fit["fits"], original["fits"], strict=True):
        if (
            any(report[k] != expected[k] for k in keys)
            or records.sha(net.encode()) != report["integer_sha256"]
        ):
            raise ValueError("inconsistent training or predictor record")
    return data


def paths(name):
    key = name.removesuffix("-repeat")
    return {k: var for k, (r, var) in export.SOURCES.items() if r == key}


def check_tables(folder, name, training):
    metadata = (folder / "calibration.json").read_bytes()
    report = json.loads(metadata)
    expected = paths(name)
    if set(report["models"]) != {v for v in expected.values() if v}:
        raise ValueError("unexpected calibrated model inventory")
    matches = {}
    for key, var in expected.items():
        if var is None:
            continue
        data = (folder / (var + ".swn")).read_bytes()
        export.load_weights(key, training, metadata, data)
        matches[key] = data == export.FILES[key].read_bytes()
    return matches


def train(features, root, name, device):
    plan = info(name)["plan"]
    mode = info(name)["transform"]
    dest = root / name

    def fit(out):
        args = []
        for key in ("warm", "steps", "every", "batch", "seed"):
            args.extend(("--" + key, str(plan[key])))
        python("train", features, out, "--mode", mode, "--device", device, *args)

    def calibrate(out):
        controls = ["--controls"] if plan["seed"] == 53 else []
        python("calibrate", features, dest, out, "--device", device, *controls)

    stage(dest, fit, lambda path: check_fit(path, name, device))
    training = check_fit(dest, name, device)
    stage(dest / "calibrated", calibrate, lambda path: check_tables(path, name, training))
    matches = check_tables(dest / "calibrated", name, training)
    if name.startswith("joint-53"):
        matches["prior"] = (dest / "uncalibrated.swn").read_bytes() == export.FILES[
            "prior"
        ].read_bytes()
    print(
        name, "matched published SWN2 files", sum(matches.values()), "/", len(matches), flush=True
    )
    return matches


def run(streams, root, tool, device, full, exact, keep_features=False):
    from grid.research.prepare import checked_chips

    lock.verify()
    for role in DRAW:
        checked_chips(role, streams / role)
    jobs = ALL if full else ("joint-53",)
    root.mkdir(parents=True, exist_ok=True)
    different = []
    # Build one mode at a time. Temporary features are discarded on exit.
    for mode in ("joint", "spatial"):
        runs = [name for name in jobs if info(name)["transform"] == mode]
        if not runs:
            continue
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            features = root / "features" if keep_features else Path(tmp)
            for role in DRAW:
                extract(tool, streams, features, mode, role)
            for name in runs:
                matches = train(features, root, name, device)
                different.extend((name, key) for key, matched in matches.items() if not matched)
    if full:
        # Compare all nine artifacts between the two local lead fits. Do not
        # require the host environment field to match the original machine.
        if export.products(root / "joint-53") != export.products(root / "joint-53-repeat"):
            raise ValueError("the two local lead runs differ")
        print("Both local lead runs agree, including curves and histograms")
    if different:
        print("Differences from published models", different)
        if exact:
            raise ValueError("published model bytes differ")
    else:
        print("All requested SWN2 files match the repository")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("streams", type=Path, help="folder with train/ and validation/ subdirectories")
    p.add_argument("output", type=Path, help="new directory or a previous run to verify and resume")
    p.add_argument(
        "--tool",
        type=Path,
        default=Path("grid/target/release")
        / ("swathgrid-tools.exe" if os.name == "nt" else "swathgrid-tools"),
    )
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--all", action="store_true", help="fit all four models and repeat the lead")
    p.add_argument("--exact", action="store_true", help="fail on any different SWN2 bytes")
    p.add_argument(
        "--keep-features",
        action="store_true",
        help="retain and reuse the checked feature streams under output/features",
    )
    args = p.parse_args()
    run(
        args.streams,
        args.output,
        args.tool.resolve(),
        args.device,
        args.all,
        args.exact,
        args.keep_features,
    )


if __name__ == "__main__":
    main()

"""Check fit and calibration IDs and materialize the exact model suite."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from . import images, model, panel

MODELS = panel.STUDY.parent / "models"
SOURCES = {
    "full-53": ("joint-53", "full"),
    "full-89": ("joint-89", "full"),
    "full-167": ("joint-167", "full"),
    "spatial-53": ("spatial-53", "full"),
    "median-53": ("joint-53", "median"),
    "spatial-median-53": ("spatial-53", "median"),
    "scale-53": ("joint-53", "scale"),
    "location-53": ("joint-53", "location"),
    "no-gates-53": ("joint-53", "no-gates"),
    "no-offset-53": ("joint-53", "no-offset"),
    "prior": ("joint-53", None),
}
FILES = {
    k: (MODELS / "cloudsen12-v2.swn" if k == "full-53" else MODELS / "comparison" / f"{k}.swn")
    for k in SOURCES
}
RUNS = tuple(dict.fromkeys(run for run, _ in SOURCES.values()))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def products(folder):
    names = ["train.json", "uncalibrated.swn", "calibrated/calibration.json"]
    names.extend(
        f"calibrated/{name}.swn" for run, name in SOURCES.values() if run == "joint-53" and name
    )
    return {name: (folder / name).read_bytes() for name in names}


def load_weights(key, fit_data, calibration, data):
    run, variant = SOURCES[key]
    fit = json.loads(fit_data)
    checks = json.loads(calibration)
    spectral, nets, _ = model.parse(data)
    if (
        checks["train_sha256"] != digest(fit_data)
        or fit["transform"] != checks["transform"]
        or fit["plan"]["seed"] != checks["seed"]
        or run != f"{checks['transform']}-{checks['seed']}"
        or spectral != (fit["transform"] == "joint")
    ):
        raise ValueError("fit and calibration reports disagree")
    if variant is None:
        expected = fit["uncalibrated_sha256"]
    else:
        row = checks["models"][variant]
        expected = row["sha256"]
        if f"{int.from_bytes(data[-4:], 'little'):08x}" != row["id"]:
            raise ValueError("wrong model ID")
    if digest(data) != expected:
        raise ValueError(f"model digest mismatch for {key}")
    if variant in (None, "full"):
        for net, group in zip(nets, fit["fits"], strict=True):
            if digest(net.encode()) != group["integer_sha256"]:
                raise ValueError(f"expert digest mismatch for {key}")
    return data


def collect(root, target, *, write=False):
    output = target / "study" / "records"
    files = {}
    for run in RUNS:
        files[output / f"fit-{run}.json"] = (root / run / "train.json").read_bytes()
        files[output / f"calibration-{run}.json"] = (
            root / run / "calibrated/calibration.json"
        ).read_bytes()
    for key, (run, variant) in SOURCES.items():
        name = f"calibrated/{variant}.swn" if variant else "uncalibrated.swn"
        data = load_weights(
            key,
            files[output / f"fit-{run}.json"],
            files[output / f"calibration-{run}.json"],
            (root / run / name).read_bytes(),
        )
        files[target / FILES[key].relative_to(MODELS.parent)] = data
    a = products(root / "joint-53")
    b = products(root / "joint-53-repeat")
    if a != b:
        raise ValueError("lead fit or calibration did not reproduce")
    repeat = {
        "seed": 53,
        "fits": 2,
        "sha256": {name: digest(v) for name, v in a.items()},
    }
    files[output / "repeat.json"] = (json.dumps(repeat, indent=2) + "\n").encode("ascii")
    for path, data in files.items():
        if write:
            path.parent.mkdir(parents=True, exist_ok=True)
            images.store(path, data)
        if data != path.read_bytes():
            raise ValueError(f"export mismatch at {path}")
    print("checked", len(SOURCES), "models and", len(a), "identical repeat artifacts")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path, help="create missing artifacts under this grid directory")
    a = p.parse_args()
    collect(a.root, a.output or MODELS.parent, write=a.output is not None)


if __name__ == "__main__":
    main()

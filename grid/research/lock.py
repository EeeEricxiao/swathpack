"""Check the separate pre-test inventory and the original experiment snapshot."""

from __future__ import annotations

import argparse
import json

from . import export, images, panel, records, scenes, scores

FROZEN = panel.STUDY / "freeze.json"
TOP = records.ROOT
GRID = panel.STUDY.parent


def inventory():
    paths = [
        TOP / "study/freeze.json",
        TOP / "study/records/cloudsen12.csv",
        TOP / "study/records/transfer.csv",
        TOP / "Cargo.toml",
        TOP / "Cargo.lock",
        *sorted((TOP / "src").rglob("*.rs")),
        *sorted((TOP / "research").glob("*.py")),
        *sorted((TOP / "transfer").glob("*.py")),
        records.OLD,
        GRID / "Cargo.toml",
        GRID / "Cargo.lock",
        GRID / "__init__.py",
        *sorted((GRID / "src").rglob("*.rs")),
        *sorted((GRID / "research").glob("*.py")),
        *export.FILES.values(),
        *(
            panel.STUDY / n
            for n in (
                "selection.md",
                "sites.csv",
                "split.json",
                "development.md",
                "training.md",
                "measurement.md",
            )
        ),
        *(
            images.RECORDS / n
            for n in (
                "tune.json",
                "tune-times-ns.json",
                "repeat.json",
                "train-sources.csv",
                "train-chips.csv",
                "train-streams.json",
            )
        ),
        *sorted(images.RECORDS.glob("validation*.csv")),
        *sorted(images.RECORDS.glob("validation*.json")),
        *(
            images.RECORDS / f"{p}-{run}.json"
            for p in ("fit", "calibration")
            for run in export.RUNS
        ),
    ]
    if len(set(paths)) != len(paths):
        raise ValueError("repeated inventory path")
    return {
        p.relative_to(TOP).as_posix(): records.sha(p.read_bytes())
        for p in sorted(paths, key=lambda p: p.relative_to(TOP).as_posix())
    }


def snapshot():
    return {
        "version": 2,
        "lead": records.LEAD,
        "primary": records.PRIMARY,
        "spatial_comparator": "spatial-53",
        "neural_comparator": "median-53",
        "model_ids": records.model_ids(),
        "files": inventory(),
    }


def verify():
    if not FROZEN.is_file() or json.loads(FROZEN.read_bytes()) != snapshot():
        raise ValueError("the grid pre-test inventory changed")
    # The original study and the follow-up have different locks. Both apply.
    original = TOP / "study/freeze.json"
    for name, digest in json.loads(original.read_bytes())["files"].items():
        if records.sha((TOP / name).read_bytes()) != digest:
            raise ValueError(f"original comparison changed in {name}")
    print("verified both pre-test inventories", records.sha(FROZEN.read_bytes()), flush=True)


def check_development():
    result = scores.score("validation")
    if (images.RECORDS / "validation-summary.json").read_bytes() != scores.payload(result):
        raise ValueError("validation summary differs")
    scenes.analyze("validation", (images.RECORDS / "validation-scenes.csv").read_bytes())
    group_sets = {}
    for run in export.RUNS:
        fit = json.loads((images.RECORDS / f"fit-{run}.json").read_bytes())
        plan = fit["plan"]
        if (plan["batch"], plan["warm"], plan["steps"], plan["every"], plan["evaluation"]) != (
            8192,
            1536,
            24576,
            1024,
            262144,
        ) or len(fit["fits"]) != 4:
            raise ValueError("unexpected fit plan")
        for g, row in enumerate(fit["fits"]):
            best = min((r for r in row["curve"] if r["quantized"]), key=lambda r: r["validation"])
            if (
                g != row["group"]
                or row["seed"] != plan["seed"] * 4 + g
                or row["updates"] != plan["warm"] + plan["steps"]
                or (row["best_step"], row["best_validation"]) != (best["step"], best["validation"])
                or row["validation_sample"] != plan["evaluation"]
            ):
                raise ValueError("wrong seed or checkpoint selection")
            shared = (row["train_rows"], row["validation_rows"], row["validation_indices_sha256"])
            if shared != group_sets.setdefault(g, shared):
                raise ValueError("unpaired fits")
    repeat = json.loads((images.RECORDS / "repeat.json").read_bytes())
    files = {
        "train.json": images.RECORDS / "fit-joint-53.json",
        "calibrated/calibration.json": images.RECORDS / "calibration-joint-53.json",
    }
    for name, (run, variant) in export.SOURCES.items():
        if run == "joint-53":
            files[f"calibrated/{variant}.swn" if variant else "uncalibrated.swn"] = export.FILES[
                name
            ]
    if repeat != {
        "seed": 53,
        "fits": 2,
        "sha256": {k: records.sha(p.read_bytes()) for k, p in files.items()},
    }:
        raise ValueError("repeat mismatch")


def create():
    from . import tune

    if FROZEN.exists() or list(images.RECORDS.glob("test*")):
        raise ValueError("freeze exactly once, before obtaining test sources")
    tune.load()
    check_development()
    with FROZEN.open("xb") as f:
        f.write((json.dumps(snapshot(), indent=2) + "\n").encode("ascii"))
    verify()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--create", action="store_true", help="initialize before opening the test split")
    args = p.parse_args()
    if args.create:
        create()
    else:
        verify()
        check_development()


if __name__ == "__main__":
    main()

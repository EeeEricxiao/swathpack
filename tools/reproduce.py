"""Run individual study stages without changing the recorded evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "study/records"
ACTIONS = ("stage", "features", "fit", "tune", "validation", "test", "timing", "cross", "transfer")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def compare(got, want, strict=True):
    value = sha(got)
    equal = value == sha(want)
    print("same" if equal else "DIFFERENT", got.name, value, flush=True)
    if not equal and strict:
        raise ValueError(f"output differs from {want}")


class Run:
    def __init__(self, args):
        self.args = args
        self.work = args.work.resolve()
        self.root = self.work / "streams"
        self.records = self.work / "records"
        self.workers = ["--workers", str(args.workers)]
        self.archive = ["--archive", args.archive.resolve()]
        self.env = dict(os.environ)
        self.env.update(
            PROJ_NETWORK="OFF",
            CUBLAS_WORKSPACE_CONFIG=":4096:8",
            OMP_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="1",
            NUMBA_NUM_THREADS="1",
        )
        if args.ccsds:
            home = args.ccsds.resolve() / "src"
            if not args.show and not (home / "ccsds/__init__.py").is_file():
                raise ValueError("--ccsds must point to the pinned repository root")
            paths = [str(home), self.env.get("PYTHONPATH", "")]
            self.env["PYTHONPATH"] = os.pathsep.join(v for v in paths if v)
        self.suffix = ".exe" if os.name == "nt" else ""
        self.bin_dir = args.bin_dir.resolve()
        self.bench = self.bin_dir / ("swath-bench" + self.suffix)
        self.cli = self.bin_dir / ("swathpack" + self.suffix)
        self.sampler = self.bin_dir / ("swath-samples" + self.suffix)

    def run(self, *arguments):
        command = list(map(str, arguments))
        print("+", subprocess.list2cmdline(command), flush=True)
        if not self.args.show:
            subprocess.run(command, cwd=ROOT, env=self.env, check=True)

    def module(self, name, *args):
        self.run(sys.executable, "-m", name, *args)

    def check(self, path, name):
        if not self.args.show:
            compare(path / name, RECORDS / name)

    def stream(self, role):
        if self.args.show:
            return
        spec = json.loads((RECORDS / f"stream-{role}.json").read_bytes())
        for file, key in (("headers.bin", "headers_sha256"), ("pixels.raw", "pixels_sha256")):
            if sha(self.root / role / file) != spec[key]:
                raise ValueError(f"{role} {file} differs from the published manifest")

    def experiment(self, action, role="test"):
        self.module(
            "research.experiment",
            action,
            "--streams",
            self.root,
            "--out",
            self.records,
            "--bench",
            self.bench,
            "--cli",
            self.cli,
            "--role",
            role,
            *self.archive,
            *self.workers,
        )

    def stage(self):
        self.module("research.boundary", *self.archive)
        self.module("research.audit_split", *self.archive)
        self.module("research.stage", self.root, *self.archive)
        self.stream("train")
        self.stream("validation")

    def features(self):
        self.stream("train")
        self.stream("validation")
        bank = self.work / "filters"
        taps = self.work / "bank-taps.bin"
        self.run(self.sampler, "taps", self.root / "train/pixels.raw", taps, 5, 46273)
        self.module("research.filters", taps, bank)
        if not self.args.show:
            (self.work / "features").mkdir()
        for key, bits, seed in (
            ("validation", 4, 24109),
            ("train", 3, 13817),
            ("linear", 3, 13817),
        ):
            source = "train" if key == "linear" else key
            name = "linear.bin" if key == "linear" else "filters.bin"
            self.run(
                self.sampler,
                "rows",
                self.root / source / "pixels.raw",
                self.work / "features" / key,
                bits,
                seed,
                bank / name,
            )

    def fit(self):
        seed = self.args.seed
        dest = self.work / f"fit-{seed}"
        if self.args.repeat:
            dest = self.work / f"repeat-{seed}"
        self.module("research.train", self.work, dest, "--seed", seed, "--device", self.args.device)
        controls = ["--controls"] if seed == 37 else []
        self.module(
            "research.calibration",
            self.work,
            dest,
            dest / "deployed",
            "--device",
            self.args.device,
            *controls,
        )
        if self.args.show:
            return
        model = (
            ROOT / "models/eurosat-v1.swn"
            if seed == 37
            else ROOT / f"study/weights/full-{seed}.swn"
        )
        compare(dest / "deployed/full.swn", model, self.args.exact_fit)
        if seed == 37:
            compare(
                dest / "uncalibrated.swn",
                ROOT / "study/weights/uncalibrated-37.swn",
                self.args.exact_fit,
            )
            for name in ("scale", "location", "filters", "linear"):
                compare(
                    dest / f"deployed/{name}.swn",
                    ROOT / f"study/weights/{name}-37.swn",
                    self.args.exact_fit,
                )

    def tune(self):
        self.stream("validation")
        if not self.args.show:
            self.records.mkdir(parents=True, exist_ok=True)
        self.module("research.tune", self.root, self.records / "tune.json", *self.workers)
        self.check(self.records, "tune.json")

    def compare_split(self, role):
        if role == "test" and not (self.root / "test").exists():
            self.experiment("holdout")
        self.stream(role)
        self.experiment("native", role)
        for module, tag in (("measure", "external"), ("matched", "matched")):
            self.module(
                "research." + module,
                self.root,
                self.records / f"{tag}-{role}.csv",
                "--role",
                role,
                *self.workers,
            )
        self.experiment("merge", role)
        self.module("research.scores", "--records", self.records, "--save", "--only", role)
        for name in (f"{role}.csv", f"{role}-summary.json"):
            self.check(self.records, name)

    def timing(self):
        self.stream("test")
        self.check(self.records, "test.csv")
        self.experiment("timing")
        self.module("research.scores", "--records", self.records, "--save", "--only", "timing")

    def cross(self):
        self.stream("test")
        self.check(self.records, "test.csv")
        self.experiment("reference")
        self.check(self.records, "conformance.csv")

    def transfer(self):
        folder = self.args.cloud.resolve()
        dest = self.work / "transfer"
        self.module("transfer.source", "verify", folder)
        self.module("transfer.bench", folder, dest, self.bench, *self.workers)
        self.module("transfer.report", "--records", dest, "--save")
        for name in ("transfer.csv", "transfer-summary.json"):
            self.check(dest, name)
        val = self.root / "validation"
        self.module("transfer.diagnose", folder, dest, *([val] if val.exists() else []))

    def execute(self):
        self.module("research.experiment", "verify")
        for action in self.args.actions:
            if action in ("validation", "test"):
                self.compare_split(action)
            else:
                getattr(self, action)()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("actions", nargs="+", choices=ACTIONS)
    p.add_argument(
        "--show", action="store_true", help="print commands without reading inputs or running them"
    )
    p.add_argument("--work", type=Path, default=Path("runs/study"))
    p.add_argument(
        "--archive", type=Path, default=Path(os.getenv("SWATH_DATA", "data")) / "EuroSAT_MS.zip"
    )
    p.add_argument("--cloud", type=Path, default=Path("data/cloudsen12"))
    p.add_argument(
        "--bin-dir", type=Path, default=Path(os.getenv("CARGO_TARGET_DIR", "target")) / "release"
    )
    p.add_argument("--ccsds", type=Path, help="root of the pinned CCSDS source checkout")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--seed", type=int, choices=[37, 83, 149], default=37)
    p.add_argument(
        "--repeat", action="store_true", help="use a separate destination for a repeat fit"
    )
    p.add_argument(
        "--exact-fit",
        action="store_true",
        help="require the new weights to match the recorded bytes",
    )
    args = p.parse_args()
    if not 1 <= args.workers <= 16:
        p.error("--workers must be between 1 and 16")
    if len(set(args.actions)) != len(args.actions):
        p.error("duplicate actions in one invocation")
    Run(args).execute()


if __name__ == "__main__":
    main()

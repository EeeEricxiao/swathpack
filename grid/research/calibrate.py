"""Fit integer probability tables and matched ablations on training events only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from research import tables
from research.calibration import scale_search
from research.layout import read_records, sha
from research.train import configure

from .gates import Predictor, unpack
from .model import RECORD, Network, parse, serialize
from .train import load_matrix

CHUNK = 262144
HEADS = {
    "full": (True, True, True, True),
    "median": (False, False, False, False),
    "scale": (False, True, False, False),
    "location": (True, False, True, True),
    "no-gates": (True, True, False, False),
    "no-offset": (False, True, True, True),
}


def variant(net: Network, name: str, level: int = 0):
    """Remove heads after fitting. Keep the paired hidden weights unless all heads are off."""
    if name == "median":
        return Network.constant(level)
    weights, bias = (a.copy() for a in net.layers[-1])
    for j, enabled in enumerate(HEADS[name]):
        if not enabled:
            weights[j] = 0
            bias[j] = level * 512 if j == 1 else 0
    return Network((*net.layers[:-1], (weights, bias)))


def constants(group, net, rows, names):
    """Search 69 offsets in quarters of an octave on a fixed training subset."""
    index = np.random.default_rng(40570 + group).choice(
        len(rows), min(131072, len(rows)), replace=False
    )
    selected = rows[np.sort(index)]
    offsets = {}
    if "median" in names:
        offsets["median"] = scale_search(group, selected, selected["med"].astype(np.int32) * 8)
    if "location" in names:
        offsets["location"] = scale_search(group, selected, net.predict(selected)[:, 0])
    return offsets


def profiles(mode, controls):
    if not controls:
        return ("full",)
    if mode == "spatial":
        return ("full", "median")
    return tuple(HEADS)


@torch.inference_mode()
def populate(inputs: Path, trained: Path, dest: Path, device, controls: bool):
    configure()
    experiment = json.loads((trained / "train.json").read_bytes())
    mode = experiment["transform"]
    base = trained / "uncalibrated.swn"
    if mode not in {"joint", "spatial"} or sha(base) != experiment["uncalibrated_sha256"]:
        raise ValueError("unexpected inputs or damaged checkpoint")
    spectral, experts, _ = parse(base.read_bytes())
    if spectral != (mode == "joint") or len(experiment["fits"]) != len(experts):
        raise ValueError("wrong training mode or expert count")
    names = profiles(mode, controls)
    networks = {name: [] for name in names}
    counts = {name: np.zeros((tables.ROWS, tables.SYMBOLS), np.int64) for name in names}
    report = {
        "train_sha256": sha(trained / "train.json"),
        "transform": mode,
        "seed": experiment["plan"]["seed"],
        "groups": [],
        "models": {},
    }
    for g, net in enumerate(experts):
        fit = experiment["fits"][g]
        path = inputs / f"{mode}-train" / f"{g}.bin"
        if (
            sha(path) != fit["train_sha256"]
            or fit["group"] != g
            or hashlib.sha256(net.encode()).hexdigest() != fit["integer_sha256"]
        ):
            raise ValueError("wrong features or network weights")
        rows = read_records(path, RECORD)
        if len(rows) != fit["train_rows"]:
            raise ValueError("incomplete observation stream")
        offsets = constants(g, net, rows, names)
        report["groups"].append({"group": g, "events": len(rows), "fixed_level_offset": offsets})
        runners = {}
        for name in names:
            model = variant(net, name, offsets.get(name, 0))
            networks[name].append(model)
            wrapper = Predictor(g).to(device)
            wrapper.restore(model)
            runners[name] = wrapper
        for start in range(0, len(rows), CHUNK):
            part = rows[start : start + CHUNK]
            batch = unpack(load_matrix(part, device, g))
            for name, wrapper in runners.items():
                result = torch.stack(wrapper(batch), dim=1).to(torch.int32).cpu().numpy()
                if not start:
                    np.testing.assert_array_equal(
                        result[:4097], networks[name][-1].predict(part[:4097])
                    )
                tables.accumulate(counts[name], tables.events(g, result, part["value"]))
        print("calibrated", g, len(rows), offsets, flush=True)

    dest.mkdir(parents=True)
    for name in names:
        hist = counts[name]
        if int(hist.sum()) != sum(group["events"] for group in report["groups"]):
            raise ValueError("missing training observations")
        weights = serialize(spectral, networks[name], tables.calibrate(hist))
        parse(weights)
        path = dest / f"{name}.swn"
        path.write_bytes(weights)
        report["models"][name] = {
            "sha256": sha(path),
            "id": f"{int.from_bytes(weights[-4:], 'little'):08x}",
            "histogram_sha256": hashlib.sha256(hist.astype("<u8").tobytes()).hexdigest(),
        }
    (dest / "calibration.json").write_bytes((json.dumps(report, indent=2) + "\n").encode("ascii"))
    print("calibration", sha(dest / "calibration.json"), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("trained", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--controls", action="store_true")
    args = p.parse_args()
    populate(args.inputs, args.trained, args.output, torch.device(args.device), args.controls)


if __name__ == "__main__":
    main()

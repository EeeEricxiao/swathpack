"""Build smoothed Q15 tables and matched ablations from training rows only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import tables
from .layout import Network, parse, read_records, serialize, sha
from .learned import Predictor, unpack
from .train import configure, load_matrix

CHUNK = 262144
PROFILES = ("full", "scale", "location", "filters", "linear")


def disable(net: Network, location: bool, scale: bool, quarter: int):
    if not (location or scale):
        return Network.constant(quarter)
    w, b = (a.copy() for a in net.layers[-1])
    if not location:
        w[0] = 0
        b[0] = 0
    if not scale:
        w[1] = 0
        b[1] = quarter * 512
    return Network((*net.layers[:-1], (w, b)))


def constant_level(rows, quarter):
    return np.clip(4 * rows["exponent"].astype(np.int32) + quarter, -16, 63)


def scale_search(group, rows, mu8):
    """One scalar per group for controls with no learned uncertainty head.

    Re-estimate the residual histogram at each candidate on a fixed training
    subsample. Compare expected length under a smoothed categorical law plus
    literal bits. The selected offset is then frozen for a full training pass.
    """
    alpha = tables.prior() * 96
    costs = []
    for quarter in range(-32, 37):
        output = np.column_stack((mu8, constant_level(rows, quarter)))
        stream = tables.events(group, output, rows["value"])
        hist = np.zeros((tables.ROWS, tables.SYMBOLS), np.int64)
        tables.accumulate(hist, stream)
        counts = hist + alpha
        p = counts / counts.sum(axis=1, keepdims=True)
        cost = -(hist * np.log2(p.clip(min=np.finfo(float).tiny))).sum()
        costs.append((float(cost + stream.k.sum()) / len(rows), quarter))
    return min(costs)[1]


@torch.inference_mode()
def predict(model, rows, device):
    x = unpack(load_matrix(rows, device))
    return torch.stack(model(x), dim=1).to(torch.int32).cpu().numpy()


def variants(net, group, rows, linear, model, device):
    idx = np.random.default_rng(5300 + group).choice(
        len(rows), min(131072, len(rows)), replace=False
    )
    idx.sort()
    a = rows[idx]
    b = linear[idx]
    if not np.array_equal(a["value"], b["value"]) or not np.array_equal(a["band"], b["band"]):
        raise ValueError("different sampling order in linear control")
    estimated = predict(model, a, device)
    loc = scale_search(group, a, estimated[:, 0])
    fixed = scale_search(group, a, a["base8"])
    flat = scale_search(group, b, b["base8"]) if group == 3 else fixed
    return {
        "full": net,
        "scale": disable(net, False, True, 0),
        "location": disable(net, True, False, loc),
        "filters": Network.constant(fixed),
        "linear": Network.constant(flat),
    }


def ablated(profile, net, rows, out):
    """Reuse the full network output for filters with one or both heads zeroed."""
    if profile == "full":
        return out
    mu = rows["base8"] if profile != "location" else out[:, 0]
    log = (
        out[:, 1] if profile == "scale" else constant_level(rows, int(net.layers[-1][1][1]) // 512)
    )
    return np.column_stack([mu, log])


def population(inputs: Path, trained: Path, output: Path, device: torch.device, controls: bool):
    configure()
    log = json.loads((trained / "train.json").read_bytes())
    base = trained / "uncalibrated.swn"
    if sha(base) != log["uncalibrated_sha256"]:
        raise ValueError("wrong model")
    bank, nets, _ = parse(base.read_bytes())
    banks = {"default": bank}
    names = PROFILES if controls else ("full",)
    if controls:
        banks["linear"] = np.fromfile(inputs / "filters" / "linear.bin", "<i2").reshape(64, 10)
    models = {s: [] for s in names}
    hist = {s: np.zeros((tables.ROWS, tables.SYMBOLS), dtype=np.int64) for s in names}
    results = {"format": 1, "uncalibrated_sha256": sha(base), "profiles": {}, "features": []}
    for group, net in enumerate(nets):
        fitted = log["fits"][group]
        path = inputs / "features" / "train" / f"{group}.bin"
        if group != fitted["group"] or sha(path) != fitted["train_sha256"]:
            raise ValueError("training observations do not match")
        rows = read_records(path)
        extra = {"group": group, "rows": len(rows), "train_sha256": fitted["train_sha256"]}
        linear = rows
        if controls and group == 3:
            other = inputs / "features" / "linear" / "3.bin"
            linear = read_records(other)
            if len(linear) != len(rows):
                raise ValueError("inconsistent linear sample count")
            extra["linear_sha256"] = sha(other)
        results["features"].append(extra)
        m = Predictor(group).to(device)
        m.restore(net)
        group_nets = variants(net, group, rows, linear, m, device) if controls else {"full": net}
        for name, v in group_nets.items():
            models[name].append(v)
        for start in range(0, len(rows), CHUNK):
            a = rows[start : start + CHUNK]
            b = linear[start : start + CHUNK]
            out = predict(m, a, device)
            if (
                controls
                and group == 3
                and (
                    not np.array_equal(a["value"], b["value"])
                    or not np.array_equal(a["band"], b["band"])
                )
            ):
                raise ValueError("linear control is not paired with neural input")
            for name, network in group_nets.items():
                data = b if name == "linear" else a
                params = ablated(name, network, data, out)
                if start == 0:
                    np.testing.assert_array_equal(network.predict(data[:1025]), params[:1025])
                event = tables.events(group, params, data["value"])
                tables.accumulate(hist[name], event)
        print(group, len(rows), "training symbols", flush=True)
    output.mkdir(parents=True, exist_ok=False)
    for name in names:
        counts = tables.calibrate(hist[name])
        coeff = banks.get(name, bank)
        payload = serialize(coeff, models[name], counts)
        (output / f"{name}.swn").write_bytes(payload)
        results["profiles"][name] = {
            "sha256": hashlib.sha256(payload).hexdigest(),
            "bytes": len(payload),
            "frequencies_sha256": hashlib.sha256(counts.tobytes()).hexdigest(),
            "histogram_sha256": hashlib.sha256(hist[name].astype("<u8").tobytes()).hexdigest(),
            "symbols": int(hist[name].sum()),
            "empty_rows": int((hist[name].sum(axis=1) == 0).sum()),
            "scale_offset": [int(m.layers[-1][1][1]) // 512 for m in models[name]]
            if name in ("location", "filters", "linear")
            else None,
        }
        print(name, len(payload), results["profiles"][name]["sha256"][:12], flush=True)
    (output / "calibration.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("trained", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--controls", action="store_true")
    a = p.parse_args()
    population(a.inputs, a.trained, a.output, torch.device(a.device), a.controls)


if __name__ == "__main__":
    main()

"""Fit a robust, constant-preserving interpolation bank on training taps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from .layout import OFFSETS, ONE, TAPS, available, encode_bank, read_records, sha

BLOCK = 131072
ITERATIONS = 7


def linear():
    """Ablation and fallback for unseen supports. Interpolate or extend."""
    a = np.zeros((64, 10), np.int16)
    for code in range(1, 64):
        near = available(code) & (np.abs(OFFSETS) == 1)
        a[code, near] = ONE // int(near.sum())
    return a


def constrained(matrix):
    """Minimize v'Gv with unit DC gain and representable Q14 coefficients."""
    n = len(matrix)
    g = matrix / max(1.0, float(np.trace(matrix)))
    g = g + np.eye(n) * 1.0e-9
    v = np.linalg.solve(g, np.ones(n))
    v = v / v.sum()
    if np.max(np.abs(v)) <= 1.98:
        return v
    result = minimize(
        lambda a: (float(a @ g @ a), 2 * g @ a),
        np.full(n, 1 / n),
        jac=True,
        bounds=[(-1.98, 1.98)] * n,
        constraints={
            "type": "eq",
            "fun": lambda a: float(a.sum() - 1),
            "jac": lambda a: np.ones_like(a),
        },
        method="SLSQP",
        options={"ftol": 1.0e-13, "maxiter": 300},
    )
    if not result.success or abs(result.x.sum() - 1) > 1.0e-8:
        raise ArithmeticError(f"filter solve failed: {result.message}")
    return result.x


def quantize(weights):
    """Nearest squared-error rounding on the integer simplex with signed entries."""
    scaled = weights * ONE
    out = np.floor(scaled).astype(np.int64)
    missing = ONE - int(out.sum())
    if not 0 <= missing <= len(out):
        raise ArithmeticError("non-unit filter")
    out[np.argsort(out - scaled, kind="stable")[:missing]] += 1
    if int(out.min()) < -32768 or int(out.max()) > 32767:
        raise ArithmeticError("tap does not fit int16")
    return out.astype(np.int16)


def fit_one(records, mask):
    # On the unit-sum plane, (x - y1)'w is the prediction error. The
    # unweighted initializer then seven IRLS sweeps approximate absolute
    # error without giving an exact integer match infinite leverage.
    n = int(mask.sum())
    if n == 1:
        return np.array([ONE], dtype=np.int16)
    coef = None
    for _ in range(ITERATIONS + 1):
        moment = np.zeros((n, n))
        for pos in range(0, len(records), BLOCK):
            block = records[pos : pos + BLOCK]
            d = block["neighbors"][:, mask].astype(np.float64) - block["value"][:, None]
            if coef is None:
                moment += d.T @ d
            else:
                weight = 1 / np.hypot(d @ coef, 0.4)
                moment += d.T @ (d * weight[:, None])
        coef = constrained((moment + moment.T) * 0.5)
    return quantize(coef)


def quality(records, taps):
    total = zero = 0
    for pos in range(0, len(records), BLOCK):
        block = records[pos : pos + BLOCK]
        prediction = block["neighbors"].astype(np.int64) @ taps
        base = np.clip((prediction + 1024) >> 11, 0, 8 * 65535)
        error = base - 8 * block["value"].astype(np.int64)
        total += int(np.abs(error).sum())
        zero += int((((base + 4) >> 3) == block["value"]).sum())
    return {"absolute_eighths": total, "nearest_exact": zero}


def fit(records):
    if not len(records) or np.any((records["code"] == 0) | (records["code"] >= 64)):
        raise ValueError("no taps or invalid code")
    if not np.isin(records["band"], [4, 5, 6, 10, 11, 12]).all():
        raise ValueError("unexpected band")
    bank = linear()
    report = {}
    order = np.argsort(records["code"], kind="stable")
    counts = np.bincount(records["code"], minlength=64)
    cursor = 0
    for code, count in enumerate(counts):
        count = int(count)
        if not count:
            continue
        sample = records[order[cursor : cursor + count]]
        cursor += count
        mask = available(code)
        if np.any(sample["neighbors"][:, ~mask]):
            raise ValueError("tap outside support")
        before = quality(sample, bank[code])
        learned = count >= max(32, 4 * int(mask.sum()))
        if learned:
            bank[code, mask] = fit_one(sample, mask)
        report[str(code)] = {
            "n": count,
            "fitted": learned,
            "linear": before,
            "selected": quality(sample, bank[code]),
            "coefficients": bank[code].tolist(),
        }
    return bank, report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("taps", type=Path)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    records = read_records(args.taps, TAPS)
    bank, report = fit(records)
    args.directory.mkdir(parents=True, exist_ok=False)
    dest = args.directory / "filters.bin"
    dest.write_bytes(encode_bank(bank))
    (args.directory / "linear.bin").write_bytes(encode_bank(linear()))
    summary = {
        "rows": len(records),
        "taps_sha256": sha(args.taps),
        "bank_sha256": sha(dest),
        "offsets": OFFSETS.tolist(),
        "iterations": ITERATIONS,
        "codes": report,
    }
    (args.directory / "fit.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        "trained stencils",
        sum(group["fitted"] for group in report.values()),
        "of",
        len(report),
        "observed",
    )
    for key in ("linear", "selected"):
        mae = sum(v[key]["absolute_eighths"] for v in report.values()) / (8 * len(records))
        hit = sum(v[key]["nearest_exact"] for v in report.values()) / len(records)
        print(f"{key} training MAE {mae:.4f} nearest {hit:.2%}")


if __name__ == "__main__":
    main()

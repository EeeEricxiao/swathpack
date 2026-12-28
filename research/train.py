"""Fit a group of four quantization-aware predictors from the native observations."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .layout import RECORD, read_records, serialize, sha
from .learned import Predictor, bits, unpack
from .tables import ROWS, SYMBOLS, calibrate


@dataclass(frozen=True)
class Plan:
    seed: int = 37
    batch: int = 8192
    warm: int = 1024
    steps: int = 12288
    every: int = 1024
    evaluation: int = 262144
    rate: float = 0.003
    end_rate: float = 0.00012

    def check(self):
        if (
            not 0 <= self.seed < 2**32
            or min(self.batch, self.steps, self.every, self.evaluation) < 1
            or self.steps % self.every
            or self.steps < self.every
            or self.warm < 0
            or not 0 < self.end_rate <= self.rate < 1
        ):
            raise ValueError("invalid training plan")

    def lr(self, step):
        t = max(0, step - self.warm - 1) / max(1, self.steps - 1)
        return self.end_rate + (self.rate - self.end_rate) * (1 + math.cos(t * math.pi)) * 0.5


def configure():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)


def load_matrix(records, device):
    """Copy once, in bounded host memory, keeping samples in 56-byte wire format."""
    out = torch.empty((len(records), RECORD.itemsize), dtype=torch.int8, device=device)
    block = 1 << 19
    for start in range(0, len(records), block):
        a = np.array(records[start : start + block], copy=True)
        if (
            np.any(a["exponent"] > 15)
            or np.any(a["band"] >= 13)
            or np.any(a["x"] == -128)
            or a["base8"].min() < 0
            or a["base8"].max() > 65535 * 8
        ):
            raise ValueError("invalid sample")
        out[start : start + len(a)].copy_(torch.from_numpy(a.view(np.int8).reshape(len(a), -1)))
    return out


@torch.no_grad()
def evaluate(model, validation):
    scores = []
    for rows in validation.split(32768):
        batch = unpack(rows)
        scores.append(bits(batch.value, *model(batch)))
    # Fixed CPU reduction in float64 keeps checkpoint selection independent
    # of the order in which a GPU reduction happens to accumulate the rows.
    return float(torch.cat(scores).cpu().numpy().mean(dtype=np.float64))


def train_one(group, train, validation, plan, device, capture):
    plan.check()
    if not len(train) or not len(validation):
        raise ValueError("empty observations")
    if capture and (device.type != "cuda" or plan.every < 8):
        raise ValueError("CUDA graphs require a GPU and at least eight steps per interval")
    # Reuse the same validation subset for each seed. Draw uniformly from
    # all chips, not a prefix of records sorted by scene class.
    index = np.random.default_rng(820 + group).choice(
        len(validation), size=min(plan.evaluation, len(validation)), replace=False
    )
    index.sort()
    valid = load_matrix(validation[index], device)
    raw = load_matrix(train, device)
    seed = plan.seed * 4 + group
    torch.manual_seed(seed)
    model = Predictor(group).to(device)
    rate = torch.tensor(plan.rate, device=device) if capture else plan.rate
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=rate,
        weight_decay=0.001,
        capturable=capture,
        fused=device.type == "cuda",
    )
    train_loss = torch.zeros((), device=device)

    def update(quantized):
        choice = torch.randint(len(raw), (plan.batch,), device=device)
        batch = unpack(torch.index_select(raw, 0, choice))
        optimizer.zero_grad(set_to_none=True)
        pred = model(batch, quantized)
        loss = bits(batch.value, *pred).mean()
        train_loss.add_(loss.detach())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

    curve = []
    best = float("inf")
    winner = None
    chosen = 0
    graph = None
    last = 0
    t0 = time.perf_counter()
    print("group", group, "train", len(train), "validation", len(index), "seed", seed, flush=True)
    for step in range(1, plan.warm + plan.steps + 1):
        relative = step - plan.warm
        lr = plan.lr(step)
        if capture:
            rate.fill_(lr)
        else:
            optimizer.param_groups[0]["lr"] = lr
        if capture and relative == 8:
            # The capture itself records commands but does not execute an
            # extra optimizer step. The default generator advances on replay.
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                update(True)
        if graph is None:
            update(relative > 0)
        else:
            graph.replay()
        if relative < 0 or relative % plan.every:
            continue
        if any(state["step"].item() != step for state in optimizer.state.values()):
            raise RuntimeError("unexpected optimizer update count")
        train_mean = train_loss.item() / (step - last)
        last = step
        train_loss.zero_()
        val = evaluate(model, valid)
        if not math.isfinite(train_mean + val):
            raise ArithmeticError("nonfinite training history")
        curve.append(
            dict(step=step, quantized=relative > 0, rate=lr, train=train_mean, validation=val)
        )
        if relative > 0 and val < best:
            winner = model.export()
            chosen = step
            best = val
        print(
            f"  {step:6d} train {train_mean:.6f} valid {val:.6f} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
    if winner is None:
        raise RuntimeError("no quantized checkpoint")
    # Check the selected integer network on a disjoint host implementation.
    model.restore(winner)
    q = valid[:4097]
    with torch.no_grad():
        saved = torch.stack(model(unpack(q)), 1).cpu().numpy()
    np.testing.assert_array_equal(saved, winner.predict(validation[index[: len(q)]]))
    if evaluate(model, valid) != best:
        raise ValueError("selected integer network differs from validation checkpoint")
    return winner, {
        "group": group,
        "seed": seed,
        "validation_sample": len(index),
        "validation_indices_sha256": hashlib.sha256(index.astype("<u8").tobytes()).hexdigest(),
        "updates": plan.warm + plan.steps,
        "curve": curve,
        "best_step": chosen,
        "best_validation": best,
        "integer_sha256": hashlib.sha256(winner.encode()).hexdigest(),
    }


def fit(inputs: Path, dest: Path, plan: Plan, device: torch.device, capture: bool):
    configure()
    plan.check()
    dest.mkdir(parents=True, exist_ok=False)
    bank = inputs / "filters" / "filters.bin"
    coeff = np.fromfile(bank, "<i2").reshape(64, 10)
    models = []
    log = {
        "format": 1,
        "plan": asdict(plan),
        "capture": capture,
        "bank_sha256": sha(bank),
        "environment": {
            "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
            "system": platform.system(),
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": str(np.__version__),
            "cuda": torch.version.cuda,
        },
        "fits": [],
    }
    for g in range(4):
        train = inputs / "features" / "train" / f"{g}.bin"
        valid = inputs / "features" / "validation" / f"{g}.bin"
        records = read_records(train)
        evaluation = read_records(valid)
        if capture:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                net, info = train_one(g, records, evaluation, plan, device, True)
            torch.cuda.current_stream().wait_stream(stream)
        else:
            net, info = train_one(g, records, evaluation, plan, device, False)
        models.append(net)
        log["fits"].append(
            {
                **info,
                "train_rows": len(records),
                "validation_rows": len(evaluation),
                "train_sha256": sha(train),
                "validation_sha256": sha(valid),
            }
        )
    counts = calibrate(np.zeros((ROWS, SYMBOLS), np.int64))
    payload = serialize(coeff, models, counts)
    (dest / "uncalibrated.swn").write_bytes(payload)
    log["uncalibrated_sha256"] = hashlib.sha256(payload).hexdigest()
    (dest / "train.json").write_text(
        json.dumps(log, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    print("candidate", log["uncalibrated_sha256"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--seed", type=int, default=37)
    p.add_argument("--steps", type=int, default=Plan.steps)
    p.add_argument("--warm", type=int, default=Plan.warm)
    p.add_argument("--batch", type=int, default=Plan.batch)
    p.add_argument("--every", type=int, default=Plan.every)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument(
        "--eager", action="store_true", help="Do not capture the optimizer in a CUDA graph"
    )
    a = p.parse_args()
    plan = Plan(seed=a.seed, batch=a.batch, warm=a.warm, steps=a.steps, every=a.every)
    fit(a.inputs, a.dest, plan, torch.device(a.device), a.device == "cuda" and not a.eager)


if __name__ == "__main__":
    main()

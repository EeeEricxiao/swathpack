import numpy as np
import pytest
import torch

from research.layout import RECORD
from research.train import Plan, configure, train_one


def observations(seed):
    rng = np.random.default_rng(seed)
    data = np.zeros(4096, RECORD)
    x = data["x"]
    x[:] = rng.integers(-72, 73, size=x.shape)
    data["exponent"] = 6
    data["base8"] = 2048 * 8
    data["value"] = np.rint(2048 + 0.5 * x[:, 0] + rng.normal(0, 4, len(x)))
    return data


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
        ),
    ],
)
def test_repeatable_updates_and_integer_selection(device):
    configure()
    plan = Plan(seed=282, batch=512, warm=24, steps=128, every=64, evaluation=2047)
    train = observations(37)
    valid = observations(149)

    def run():
        return train_one(0, train, valid, plan, torch.device(device), device == "cuda")

    first, a = run()
    second, b = run()
    assert a == b and first.encode() == second.encode()
    assert a["updates"] == 152
    assert a["best_step"] in (88, 152)
    assert a["best_validation"] < a["curve"][0]["validation"]
    assert a["best_validation"] == min(row["validation"] for row in a["curve"] if row["quantized"])


@pytest.mark.parametrize(
    "change", [{"seed": -1}, {"every": 0}, {"rate": 0}, {"warm": -2}, {"steps": 99}]
)
def test_invalid_schedule(change):
    with pytest.raises(ValueError):
        Plan(**change).check()

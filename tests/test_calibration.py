import json

import numpy as np
import pytest
import torch

from research import calibration
from research.filters import linear
from research.layout import encode_bank, parse, sha
from research.train import Plan, fit
from tests.test_train import observations


def test_scale_search_does_not_use_validation():
    records = observations(10)
    with np.errstate(divide="raise", invalid="raise"):
        a = calibration.scale_search(0, records, records["base8"])
    assert -32 <= a <= 36


def test_model_fit_and_calibration_without_test_data(tmp_path):
    fake = tmp_path / "inputs"
    (fake / "filters").mkdir(parents=True)
    for name in ["linear", "filters"]:
        (fake / "filters" / f"{name}.bin").write_bytes(encode_bank(linear()))
    for role in ["train", "validation", "linear"]:
        directory = fake / "features" / role
        directory.mkdir(parents=True)
        for g in range(4):
            a = observations(g + 10 if role == "validation" else g)
            if role == "linear" and g == 3:
                a["base8"] -= 17
            a.tofile(directory / f"{g}.bin")
    trained = tmp_path / "trained"
    dest = tmp_path / "models"
    device = torch.device("cpu")
    fit(fake, trained, Plan(batch=128, steps=20, warm=2, every=10, evaluation=128), device, False)
    calibration.population(fake, trained, dest, device, True)
    report = json.loads((dest / "calibration.json").read_bytes())
    assert set(report["profiles"]) == set(calibration.PROFILES)
    for name, info in report["profiles"].items():
        p = dest / f"{name}.swn"
        assert info["sha256"] == sha(p)
        assert info["symbols"] == 4 * 4096
        _, nets, _ = parse(p.read_bytes())
        if name in ("linear", "filters"):
            assert all(not np.any(n.layers[-1][0]) for n in nets)
    first = fake / "features" / "train" / "0.bin"
    first.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="do not match"):
        calibration.population(fake, trained, tmp_path / "failed", device, False)

from __future__ import annotations

import numpy as np
import pytest
import torch

from research.layout import RECORD
from research.learned import EPS, Predictor, bits, straight, unpack
from tests.test_model_layout import networks


def test_straight_rounding_and_derivative():
    x = torch.tensor([-1.51, -1.5, -1.49, -0.5, 0, 0.5, 0.51, 1.5], requires_grad=True)
    result = straight(x, 1)
    assert result.tolist() == [-2, -1, -1, 0, 0, 1, 1, 2]
    result.sum().backward()
    assert x.grad.tolist() == [1.0] * 8


def test_discrete_logistic_at_center_and_extreme_tails():
    y = torch.tensor([512.0, 65535, 7, 815, 0, 403])
    mu = y.clone()
    mu[[1, 4]] = torch.tensor([0.0, 65535.0])
    mu.requires_grad_(True)
    scale = torch.tensor([-16.0, -16, 0, 24, 0, 63], requires_grad=True)
    score = bits(y, mu * 8, scale)
    known = np.tanh(np.pi / (4 * np.sqrt(3) * np.exp2(scale.detach().numpy().astype(float) / 4)))
    known[1] = known[4] = 0
    np.testing.assert_allclose(
        score.detach(), -np.log2((1 - EPS) * known + EPS / 65536), rtol=1.0e-5, atol=1.0e-6
    )
    score.sum().backward()
    assert torch.isfinite(scale.grad).all() and torch.isfinite(mu.grad).all()


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
        ),
    ],
)
def test_quantized_predictions_are_exact(device):
    torch.set_float32_matmul_precision("highest")
    rng = np.random.default_rng(421)
    a = np.zeros(8193, dtype=RECORD)
    a["x"] = rng.integers(-127, 128, a["x"].shape, dtype=np.int8)
    a["value"] = rng.integers(0, 65536, len(a))
    a["exponent"] = rng.integers(0, 16, len(a))
    a["base8"] = rng.integers(0, 8 * 65535 + 1, len(a))
    a["band"] = rng.integers(0, 13, len(a))
    packed = torch.from_numpy(a.view("i1").reshape(len(a), -1)).to(device)
    batch = unpack(packed)
    np.testing.assert_array_equal(batch.value.cpu(), a["value"])
    np.testing.assert_array_equal(batch.exponent.cpu(), a["exponent"])
    for g, net in enumerate(networks()):
        net.layers[-1][0][0, :] //= 8
        net.layers[-1][0][1, :] //= 4
        m = Predictor(g).to(device)
        m.restore(net)
        assert m.export().encode() == net.encode()
        with torch.no_grad():
            mu8, level = m(batch)
        native = torch.stack((mu8, level), dim=1).cpu().numpy()
        np.testing.assert_array_equal(native, net.predict(a))


def test_quantized_gradients():
    torch.manual_seed(52)
    m = Predictor(2)
    rows = torch.zeros((33, 56), dtype=torch.int8)
    rows[:, :48].random_(-127, 128)
    rows[:, 52] = 3
    batch = unpack(rows)
    bits(batch.value, *m(batch)).mean().backward()
    for param in m.parameters():
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0

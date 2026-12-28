"""Quantization-aware entropy model with a deployment-equivalent forward pass."""

from __future__ import annotations

import math
import sys
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .layout import LAYERS, RECORD, WIDTH, Network

W = (128, 128, 64)
B = (8192, 4096, 2048)
EPS = 1e-3
SCALE = math.pi / math.sqrt(3)


def straight(x: torch.Tensor, levels: int):
    """Nearest multiple of 1/levels, ties up. Identity derivative in the interior."""
    q = (x.detach() * levels + 0.5).floor() / levels
    # Preserve q exactly even when the floating optimizer parameter is tiny.
    return q + (x - x.detach())


def bounded(x: torch.Tensor, levels: int, limit: int):
    return straight(x.clamp(-limit / levels, limit / levels), levels)


class Batch(NamedTuple):
    features: torch.Tensor
    base8: torch.Tensor
    value: torch.Tensor
    exponent: torch.Tensor


def unpack(rows: torch.Tensor):
    """View a minibatch of packed little-endian records with no CPU transform."""
    if (
        sys.byteorder != "little"
        or rows.dtype != torch.int8
        or rows.ndim != 2
        or rows.shape[1] != RECORD.itemsize
    ):
        raise ValueError("expected signed byte records on a little-endian host")
    words = rows.view(torch.int32)
    metadata = words[:, 13]
    return Batch(
        rows[:, :WIDTH].float() / 64,
        words[:, 12].float(),
        (metadata & 65535).float(),
        ((metadata >> 16) & 255).float(),
    )


class Predictor(nn.Module):
    """Two clipped hidden layers followed by normalized location and log deviation."""

    def __init__(self, group: int):
        super().__init__()
        if group not in range(4):
            raise ValueError("invalid group")
        self.layers = nn.ModuleList(nn.Linear(n, m) for m, n in LAYERS)
        for layer in self.layers[:-1]:
            nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
            nn.init.constant_(layer.bias, 0.10)
        nn.init.uniform_(self.layers[-1].weight, -0.015, 0.015)
        with torch.no_grad():
            self.layers[-1].bias[0] = 0
            self.layers[-1].bias[1] = (-1.0, -1.5, -1.0, -0.5)[group]

    def forward(self, batch: Batch, quantized: bool = True):
        # With TF32 disabled, all products and partial sums in quantized mode
        # are dyadic FP32 values with fewer than 22 significant bits.
        x = batch.features
        for j, layer in enumerate(self.layers):
            if quantized:
                w = bounded(layer.weight, W[j], 127)
                bias = bounded(layer.bias, B[j], 1 << 20)
                x = F.linear(x, w, bias)
            else:
                x = layer(x)
            if j < 2:
                x = x.clamp(0, 127 / 32)
                if quantized:
                    x = straight(x, 32)
        # A shift applied to an exactly quantized output is an exact power
        # of two. Keep large corrections distinct until the final clamp.
        unit = (1 << batch.exponent.to(torch.int32)).float()
        delta = x[:, 0] * (8 * unit)
        scale = x[:, 1] * 4
        if quantized:
            delta = straight(delta, 1)
            scale = straight(scale, 1)
        return (batch.base8 + delta).clamp(0, 8 * 65535), (batch.exponent * 4 + scale).clamp(
            -16, 63
        )

    @torch.no_grad()
    def export(self) -> Network:
        layers = []
        for layer, w, b in zip(self.layers, W, B, strict=True):
            weights = (bounded(layer.weight, w, 127) * w).to(torch.int8)
            bias = (bounded(layer.bias, b, 1 << 20) * b).to(torch.int32)
            layers.append((weights.cpu().numpy(), bias.cpu().numpy()))
        return Network(tuple(layers))

    @torch.no_grad()
    def restore(self, net: Network):
        for layer, (weights, bias), w, b in zip(self.layers, net.layers, W, B, strict=True):
            layer.weight.copy_(torch.tensor(weights.astype(np.float32)) / w)
            layer.bias.copy_(torch.tensor(bias.astype(np.float32)) / b)


def bits(y: torch.Tensor, mu8: torch.Tensor, level: torch.Tensor):
    """Robust integrated logistic mass. Each integer covers [y-0.5,y+0.5).

    The analytic surrogate only drives learning. The deployed entropy coder
    uses a separate histogram of discretized training events. A small uniform
    component limits gradients on gross, early prediction errors.
    """
    inv = SCALE * torch.exp2(-level * 0.25)
    z = (y - mu8 * 0.125) * inv
    log_mass = (
        F.logsigmoid(z + inv * 0.5) + F.logsigmoid(inv * 0.5 - z) + torch.log(-torch.expm1(-inv))
    )
    return -torch.log2((1 - EPS) * log_mass.exp() + EPS / 65536)

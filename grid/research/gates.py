"""Fit a gated predictor with the same discrete forward path as the decoder."""

from __future__ import annotations

import sys
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from research.learned import B, W, bounded, straight

from .model import LAYERS, RECORD, WIDTH, Network


class Batch(NamedTuple):
    features: torch.Tensor
    med: torch.Tensor
    raw: torch.Tensor
    plane: torch.Tensor
    value: torch.Tensor
    exponent: torch.Tensor


def unpack(rows: torch.Tensor):
    if (
        sys.byteorder != "little"
        or rows.dtype != torch.int8
        or rows.ndim != 2
        or rows.size(1) != RECORD.itemsize
    ):
        raise ValueError("expected signed byte records on a little-endian host")
    words = rows.view(torch.int32)
    return Batch(
        rows[:, :WIDTH].float() / 64,
        (words[:, 16] & 65535).float(),
        ((words[:, 16] >> 16) & 65535).float(),
        (words[:, 17] & 65535).float(),
        ((words[:, 17] >> 16) & 65535).float(),
        (words[:, 18] & 255).float(),
    )


def mix(first, second, coefficient, quantized):
    gate = coefficient.clamp(0, 1)
    if quantized:
        gate = straight(gate, 16)
    # Inputs are in eighths. The largest numerator in this Q4
    # interpolation is 16*8*65535, below the exact FP32 integer limit.
    step = (second * 8 - first) * gate
    return first + (straight(step, 1) if quantized else step)


class Predictor(nn.Module):
    """Shared hidden representation, two interpolation gates, location and scale."""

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
            self.layers[-1].bias[1] = 0.2
            self.layers[-1].bias[2] = 0.25
            self.layers[-1].bias[3] = 0.25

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

        candidate = mix(batch.med * 8, batch.plane, x[:, 3], quantized)
        center = mix(candidate, batch.raw, x[:, 2], quantized)
        correction = x[:, 0] * (8 * (1 << batch.exponent.to(torch.int32)).float())
        scale = x[:, 1] * 4
        if quantized:
            # Corrections above this range saturate the final location.
            correction = straight(correction.clamp(-524288, 524288), 1)
            scale = straight(scale, 1)
        return (center + correction).clamp(0, 8 * 65535), (batch.exponent * 4 + scale).clamp(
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

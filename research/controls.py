"""Independent lossless controls for 64 by 64 EuroSAT files.

Every call returns actual bytes. Each registered method is a fixed coding
profile known to both sides. A decoding profile cannot read the encoder's
arrays or the source image. Only run these adapters on benchmark inputs.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import imagecodecs as ic
import numpy as np
import zstandard as zstd

from .geography import PIXEL_BYTES, SHAPE

BANDS = SHAPE[-1]
BYTES_PER_PLANE = PIXEL_BYTES // BANDS


def planes(a):
    return np.ascontiguousarray(a.transpose(2, 0, 1))


def interleaved(a):
    if a.shape != (BANDS, *SHAPE[:2]):
        raise ValueError("wrong decoded band dimensions")
    return np.ascontiguousarray(a.transpose(1, 2, 0))


def render(a):
    if (
        not isinstance(a, np.ndarray)
        or a.shape != SHAPE
        or a.dtype.kind not in "ui"
        or int(a.min()) < 0
        or int(a.max()) > 65535
    ):
        raise ValueError("control decoded an invalid multispectral raster")
    return a.astype("<u2", copy=False).tobytes()


def separate(raw):
    if len(raw) <= PIXEL_BYTES:
        raise ValueError("expected a TIFF prefix")
    head = raw[:-PIXEL_BYTES]
    return struct.pack("<I", len(head)) + head, np.frombuffer(raw[-PIXEL_BYTES:], "<u2").reshape(
        SHAPE
    )


def split(packed):
    n = struct.unpack_from("<I", packed)[0]
    if n < 8 or n + 4 >= len(packed):
        raise ValueError("bad control header")
    return packed[4 : n + 4], packed[n + 4 :]


def delta(a):
    """Per-band horizontal differences modulo 2^16, zigzag and byte planes."""
    words = planes(a)
    diff = np.diff(words, axis=2, prepend=np.zeros((*words.shape[:2], 1), dtype="<u2"))
    folded = (diff << 1) ^ np.negative(diff >> 15)
    return folded.astype("<u2", copy=False).view("u1").reshape(-1, 2).T.tobytes()


def undo_delta(payload):
    raw = np.frombuffer(payload, "u1").reshape(2, -1)
    folded = raw[0].astype(np.uint16) + (raw[1].astype(np.uint16) << 8)
    diff = (folded >> 1) ^ np.negative(folded & 1)
    return interleaved(np.cumsum(diff.reshape(BANDS, *SHAPE[:2]), axis=2, dtype=np.uint16))


@dataclass(frozen=True)
class Control:
    family: str
    layout: str = "native"
    depth: str = "adapt"
    effort: int = 0
    coder: str = "sample_adaptive"
    bands: int = 3
    local: str = "wide_neighbor"
    initial: int = -1
    increment: int = 64

    def encode(self, raw: bytes) -> bytes:
        if self.family == "zstd":
            return zstd.ZstdCompressor(level=self.effort).compress(raw)
        prefix, a = separate(raw)
        if self.family == "delta":
            return zstd.ZstdCompressor(level=self.effort).compress(prefix + delta(a))
        if self.family == "bitshuffle":
            data = ic.bitshuffle_encode(planes(a)).tobytes()
            return zstd.ZstdCompressor(level=self.effort).compress(prefix + data)
        if self.family == "ccsds":
            from ccsds import CCSDS123

            band_data = planes(a).astype(np.int64)
            # Bit depth is encoded in the CCSDS header. No side channel.
            depth = 16 if self.depth == "fixed" else max(9, int(a.max()).bit_length())
            codec = CCSDS123.from_image(
                band_data,
                lossless=True,
                dynamic_range=depth,
                entropy_coder=self.coder,
                num_prediction_bands=self.bands,
                local_sum_type=self.local,
                v_min=self.initial,
                t_inc=self.increment,
            )
            return prefix + codec.compress(band_data)
        if self.layout == "independent":
            coded = [self.compress(b) for b in planes(a)]
            lengths = struct.pack("<12I", *(len(v) for v in coded[:-1]))
            return prefix + lengths + b"".join(coded)
        if self.layout == "vertical":
            a = planes(a).reshape(BANDS * SHAPE[0], SHAPE[1])
        elif self.layout == "planar":
            a = planes(a)
        elif self.layout != "native":
            raise ValueError("unknown coding layout")
        return prefix + self.compress(a)

    def compress(self, a):
        if self.family == "jpegxl":
            return ic.jpegxl_encode(
                a, lossless=True, effort=self.effort, planar=self.layout == "planar", numthreads=1
            )
        if self.family == "lerc":
            return ic.lerc_encode(a, level=0, planar=self.layout == "planar")
        depth = 16 if self.depth == "fixed" else max(9, int(a.max()).bit_length())
        if self.family == "jpegls":
            return ic.jpegls_encode(a, level=0, bitspersample=depth)
        if self.family == "jpeg2k":
            return ic.jpeg2k_encode(
                a,
                codecformat="J2K",
                mct=False,
                reversible=True,
                bitspersample=depth,
                resolutions=self.effort,
                numthreads=1,
            )
        raise ValueError("unknown control family")

    def decompress(self, data):
        if self.family == "jpegxl":
            return ic.jpegxl_decode(data, numthreads=1)
        if self.family == "lerc":
            return ic.lerc_decode(data)
        if self.family == "jpegls":
            return ic.jpegls_decode(data)
        if self.family == "jpeg2k":
            return ic.jpeg2k_decode(data, numthreads=1)
        raise ValueError("unknown coding family")

    def decode(self, packed: bytes) -> bytes:
        if self.family == "zstd":
            return zstd.ZstdDecompressor().decompress(packed)
        if self.family in ("delta", "bitshuffle"):
            header, payload = split(zstd.ZstdDecompressor().decompress(packed))
            if self.family == "delta":
                return header + render(undo_delta(payload))
            shuffled = np.frombuffer(payload, dtype="<u2").reshape(BANDS, *SHAPE[:2])
            decoded = ic.bitshuffle_decode(shuffled)
            return header + render(interleaved(decoded))
        header, payload = split(packed)
        if self.family == "ccsds":
            from ccsds import CCSDS123

            return header + render(interleaved(CCSDS123.decompress_bytes(payload)))
        if self.layout == "independent":
            fields = struct.unpack_from("<12I", payload)
            cursor = struct.calcsize("<12I")
            decoded = []
            for n in (*fields, len(payload) - cursor - sum(fields)):
                if n < 1 or n > len(payload) - cursor:
                    raise ValueError("wrong per-band length")
                decoded.append(self.decompress(payload[cursor : cursor + n]))
                cursor += n
            return header + render(interleaved(np.stack(decoded)))
        a = self.decompress(payload)
        if self.layout == "vertical":
            if a.shape != (BANDS * SHAPE[0], SHAPE[1]):
                raise ValueError("wrong stacked image size")
            a = interleaved(a.reshape(BANDS, *SHAPE[:2]))
        elif self.layout == "planar":
            a = interleaved(a)
        return header + render(a)


def candidates():
    """Candidate profiles. Select only on validation. No per-image oracle."""
    configs = {
        "zstd-19": Control("zstd", effort=19),
        "delta-19": Control("delta", effort=19),
        "bitshuffle-19": Control("bitshuffle", effort=19),
        "ccsds-default": Control("ccsds", depth="fixed"),
    }
    for family in ("jpegxl", "lerc", "jpegls", "jpeg2k"):
        layouts = {
            "jpegxl": ["native", "vertical", "planar", "independent"],
            "lerc": ["native", "vertical", "planar"],
            "jpegls": ["vertical", "independent"],
            "jpeg2k": ["vertical", "native", "independent"],
        }[family]
        for layout in layouts:
            for effort in {"jpegxl": [7, 9], "jpeg2k": [3, 5, 6]}.get(family, [0]):
                key = f"{family}-{layout}" + (f"-{effort}" if effort else "")
                configs[key] = Control(family, layout, effort=effort)
    for coder, tag in [
        ("sample_adaptive", "sample"),
        ("hybrid", "hybrid"),
        ("block_adaptive", "block"),
    ]:
        for n in (0, 3, 8, 12):
            configs[f"ccsds-{tag}-{n}"] = Control("ccsds", bands=n, coder=coder)
    for n in (3, 8):
        for local in ("narrow_neighbor", "wide_column", "narrow_column"):
            tag = local.replace("_", "-")
            configs[f"ccsds-sample-{n}-{tag}"] = Control("ccsds", bands=n, local=local)
        for start, step in [(-4, 32), (-3, 128), (1, 16)]:
            configs[f"ccsds-sample-{n}-v{start}-{step}"] = Control(
                "ccsds", bands=n, initial=start, increment=step
            )
        for tag, coder in [("hybrid", "hybrid"), ("block", "block_adaptive")]:
            configs[f"ccsds-{tag}-{n}-early"] = Control(
                "ccsds", bands=n, coder=coder, initial=-3, increment=128
            )
    for layout in ["vertical", "planar"]:
        configs[f"jpegxl-{layout}-10"] = Control("jpegxl", layout, effort=10)
    return configs

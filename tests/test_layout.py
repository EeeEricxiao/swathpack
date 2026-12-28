"""Exercise all three georeference tags and exact byte boundaries."""

import hashlib
import io

import numpy as np
import pytest
import tifffile

from research.geography import PIXEL_BYTES, SHAPE, inspect


def sample(*, epsg=32631, shape=SHAPE):
    buf = io.BytesIO()
    data = np.arange(np.prod(shape), dtype="<u2").reshape(shape)
    keys = (1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, epsg)
    tags = [
        (33550, "d", 3, (10.0, 10.0, 0.0), False),
        (33922, "d", 6, (0, 0, 0, 499680, 320, 0), False),
        (34735, "H", len(keys), keys, False),
    ]
    tifffile.imwrite(
        buf,
        data,
        extratags=tags,
        metadata=None,
        photometric="minisblack",
        planarconfig="contig",
        byteorder="<",
        rowsperstrip=4,
    )
    return buf.getvalue(), data


def test_center_and_pixel_hash():
    raw, x = sample()
    c = inspect("a", raw)
    assert c.prefix + PIXEL_BYTES == len(raw)
    assert c.pixel_sha256 == hashlib.sha256(x.tobytes()).hexdigest()
    assert c.lon == pytest.approx(3.0) and c.lat == pytest.approx(0.0)


def test_unknown_crs_dimension_or_trailing_bytes():
    with pytest.raises(ValueError, match="UTM"):
        inspect("a", sample(epsg=3857)[0])
    with pytest.raises(ValueError, match="layout"):
        inspect("a", sample(shape=(64, 64, 12))[0])
    with pytest.raises(ValueError, match="tail"):
        inspect("a", sample()[0] + b"trailing")

"""Control adapters are tested on synthetic input, without a EuroSAT checkout."""

import hashlib
import importlib.util
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("imagecodecs")
pytest.importorskip("zstandard")

from research import controls, measure, stage, tune
from research.geography import SHAPE

TUNING = json.loads((Path(__file__).resolve().parents[1] / "study/records/tune.json").read_bytes())
CONFIGS = controls.candidates()
TAGGED = sorted({*TUNING["chosen"].values(), "ccsds-default"})


def sample():
    # One low dynamic range channel and isolated high values. Include odd
    # prefix bytes so the adapters cannot depend on sample alignment.
    a = np.random.default_rng(198).integers(0, 2048, size=SHAPE, dtype="<u2")
    a[:, :, 5] &= 1
    a[0, 0, :] = np.arange(13)
    a[-1, -1, 3] = 65535
    head = b"left header!\x00"
    return head, a


def test_delta_fold_is_modular():
    head, a = sample()
    assert np.array_equal(controls.undo_delta(controls.delta(a)), a)
    with pytest.raises(ValueError, match="wrong decoded"):
        controls.interleaved(a)
    with pytest.raises(ValueError, match="invalid multispectral"):
        controls.render(a.astype(np.int32) - 1)
    with pytest.raises(ValueError, match="bad control"):
        controls.split(b"\x00" * 4 + head)
    with pytest.raises(ValueError, match="expected a TIFF"):
        controls.separate(a.tobytes())


def test_lock_and_selection():
    lock, items = stage.load()
    chosen = measure.settings(TUNING, lock, items)
    assert len(chosen) == 9 and sorted(chosen) == TAGGED
    assert len(CONFIGS) == len(TUNING["bytes"]) == 56
    for key in CONFIGS:
        values = TUNING["bytes"][key]
        assert len(values) == tune.SIZE and min(values) > 0
    assert min(TAGGED, key=lambda k: sum(TUNING["bytes"][k])) == "jpegxl-vertical-9"
    assert chosen["ccsds-default"].depth == "fixed"
    for key in ("ids", "profiles", "chosen", "regions_sha256"):
        copy = deepcopy(TUNING)
        copy[key] = None
        with pytest.raises(ValueError, match="selection"):
            measure.settings(copy, lock, items)


@pytest.mark.parametrize("key", TAGGED)
def test_selected_file_streams(key):
    if CONFIGS[key].family == "ccsds" and importlib.util.find_spec("ccsds") is None:
        pytest.skip("optional pinned CCSDS adapter")
    header, raster = sample()
    original = header + raster.tobytes()
    data = CONFIGS[key].encode(original)
    assert isinstance(data, bytes)
    assert controls.candidates()[key].decode(data) == original
    assert original == header + raster.tobytes()


def test_control_fingerprint(tmp_path):
    package = tmp_path / "ccsds"
    package.mkdir()
    path = package / "data.json"
    path.write_bytes(b"{}\n")
    before = tune.source_digest(package)
    path.write_bytes(b"{}\r\n")
    assert tune.source_digest(package) == before
    path.write_bytes(b"[]\n")
    assert tune.source_digest(package) != before
    if importlib.util.find_spec("ccsds") is not None:
        assert tune.versions() == TUNING["versions"]


def test_record_requires_exact_agreement():
    head, a = sample()
    image = a.tobytes()
    raw = head + image
    item = stage.Item(
        4,
        "sample",
        (5, 6),
        "validation",
        len(head),
        hashlib.sha256(raw).hexdigest(),
        hashlib.sha256(image).hexdigest(),
    )
    methods = {"delta-19": CONFIGS["delta-19"]}
    assert len(measure.measure_one(methods, item, raw)) == len(measure.fields(methods))

    class Broken:
        @staticmethod
        def encode(raw):
            return raw

        @staticmethod
        def decode(raw):
            return bytes([raw[0] ^ 1]) + raw[1:]

    with pytest.raises(ValueError, match="byte mismatch"):
        measure.measure_one({"bad": Broken()}, item, raw)
    with pytest.raises(ValueError, match="wrong original"):
        measure.measure_one(methods, item, raw[1:])

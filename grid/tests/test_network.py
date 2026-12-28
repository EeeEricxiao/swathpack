"""Forward-pass equality, record validation and matched ablations."""

import json
import os
import struct
import subprocess
import zlib

import numpy as np
import pytest
import torch

from grid.research import calibrate, export, gates, model, train
from research.layout import read_records
from research.train import Plan, configure


def sample(group=0, n=16384):
    rng = np.random.default_rng(group + 1337)
    rows = np.zeros(n, model.RECORD)
    rows["x"] = rng.integers(-127, 128, size=(n, model.WIDTH))
    for k in ("med", "value", "raw", "plane"):
        rows[k] = rng.integers(0, 65536, n)
    rows["exponent"] = rng.integers(0, 16, n)
    rows["band"] = rng.choice(np.flatnonzero(group == model.EXPERT), n)
    rows["group"] = group
    return rows


def test_rust_predictor_architecture():
    assert model.RECORD.itemsize == 76
    assert model.MODEL_BYTES == 94224
    for name, file in export.FILES.items():
        data = file.read_bytes()
        spectral, nets, tables = model.parse(data)
        assert spectral == ("spatial" not in name)
        assert len(nets) == 4 and all(tables.sum(axis=1) == 32768)
        assert model.serialize(spectral, nets, tables) == data


@pytest.mark.parametrize(
    ("key", "value"), [("band", 13), ("reserved", 2), ("exponent", 16), ("group", 3)]
)
def test_reject_invalid_features(key, value):
    d = sample(0, 4)
    d[key][1] = value
    with pytest.raises(ValueError, match="invalid observation"):
        model.check_rows(d)


def test_ineligible_weights_are_rejected_even_with_correct_crc():
    original = export.FILES["full-53"].read_bytes()
    with pytest.raises(ValueError):
        model.parse(original[:-1])
    damaged = bytearray(original)
    damaged[142] ^= 1
    with pytest.raises(ValueError, match="checksum"):
        model.parse(damaged)
    for at, value in [
        (0, b"X"),
        (8, b"\2"),
        (10, b"\1"),
        (12, b"\x80"),
        (12 + 64 * 48, struct.pack("<i", 1048577)),
        (12 + 4 * model.NETWORK_BYTES, b"\0\0"),
    ]:
        data = bytearray(original)
        data[at : at + len(value)] = value
        data[-4:] = struct.pack("<I", zlib.crc32(data[:-4]))
        with pytest.raises(ValueError):
            model.parse(bytes(data))


@pytest.mark.parametrize("group", range(4))
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_full_dynamic_range_torch_equals_independent_integer(group, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("optional CUDA arithmetic check")
    configure()
    rows = sample(group)
    network = model.parse(export.FILES["full-53"].read_bytes())[1][group]
    p = gates.Predictor(group).to(device)
    p.restore(network)
    assert p.export().encode() == network.encode()
    batch = gates.unpack(train.load_matrix(rows, torch.device(device), group))
    with torch.no_grad():
        result = torch.stack(p(batch), 1).cpu().numpy()
    np.testing.assert_array_equal(result, network.predict(rows))
    # Labels do not enter network prediction.
    rows["value"] ^= 65535
    np.testing.assert_array_equal(result, network.predict(rows))


def test_specified_gate_and_rounding_endpoints():
    r = sample(n=3)
    r["med"], r["raw"], r["plane"] = 12, 20, 24
    r["exponent"] = 2
    net = model.Network.constant()
    net.layers[-1][1][:] = [256, -512, 1024, 1024]
    assert net.predict(r).tolist() == [[156, 7]] * 3
    for value, expect in [(-1048576, 0), (1048576, 65535 * 8)]:
        r["exponent"] = 15
        net.layers[-1][1][0] = value
        assert np.all(net.predict(r)[:, 0] == expect)


def test_ablations_exactly_disable_intended_heads():
    full = model.parse(export.FILES["full-53"].read_bytes())[1]
    report = json.loads((export.images.RECORDS / "calibration-joint-53.json").read_bytes())
    for ablation in calibrate.HEADS:
        nets = model.parse(export.FILES[f"{ablation}-53"].read_bytes())[1]
        for g, net in enumerate(nets):
            offset = report["groups"][g]["fixed_level_offset"].get(ablation, 0)
            expected = calibrate.variant(full[g], ablation, offset)
            assert net.encode() == expected.encode()


def test_small_training_selects_eligible_quantized_checkpoint():
    configure()
    a, b = sample(2, 800), sample(2, 500)
    plan = Plan(seed=1, batch=128, warm=3, steps=8, every=4, evaluation=333)
    first, log = train.train_one(2, a, b, plan, torch.device("cpu"), False)
    second, repeat = train.train_one(2, a, b, plan, torch.device("cpu"), False)
    assert first.encode() == second.encode() and log == repeat
    assert log["best_step"] in {7, 11}
    assert len(log["curve"]) == 3 and not log["curve"][0]["quantized"]
    assert log["validation_sample"] == 333


def test_native_feature_export_and_both_modes(tmp_path):
    tool = os.environ.get("SWATHGRID_TOOLS")
    if not tool:
        pytest.skip("set SWATHGRID_TOOLS to the release extractor")
    # Include both flat and changing lines in each resolution family.
    y, x, b = np.indices((64, 64, 13))
    pitch = 1 + b % 4
    a = (x // pitch + 15 * y + 55 * b + 1000).astype("<u2") * 4
    path = tmp_path / "chip.raw"
    path.write_bytes(a.tobytes())
    for mode in ("joint", "spatial"):
        output = tmp_path / mode
        subprocess.run([tool, "rows", path, output, "0", "1", mode], check=True)
        weights = export.FILES["full-53" if mode == "joint" else "spatial-53"]
        nets = model.parse(weights.read_bytes())[1]
        for g, net in enumerate(nets):
            source = output / f"{g}.bin"
            target = output / f"{g}.out"
            rows = read_records(source, model.RECORD)
            model.check_rows(rows, g)
            if mode == "spatial":
                assert not np.any(rows["x"][:, 44:47])
                first = read_records(tmp_path / "joint" / f"{g}.bin", model.RECORD)
                np.testing.assert_array_equal(first["value"], rows["value"])
                np.testing.assert_array_equal(first["band"], rows["band"])
            subprocess.run([tool, "estimate", weights, source, target], check=True)
            observed = np.fromfile(target, "<i4").reshape(-1, 2)
            np.testing.assert_array_equal(net.predict(rows), observed)

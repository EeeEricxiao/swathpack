"""The exploratory check is reproducible without retaining any public scene bytes."""

import io
import json
from collections import Counter

import numpy as np
import pytest
import tifffile

from transfer import bench, report, source


def test_ranges(monkeypatch):
    class Reply(io.BytesIO):
        status = 206
        headers = {"Content-Range": f"bytes 5-7/{source.PART_BYTES}"}

    def open_request(req, timeout):
        assert req.full_url == source.PART and timeout > 0
        assert req.get_header("Range") == "bytes=5-7"
        return Reply(b"abc")

    monkeypatch.setattr(source, "urlopen", open_request)
    assert source.chunk(5, 3) == b"abc"
    for start, length in ((-1, 1), (0, 0), (0, 4194305), (source.PART_BYTES, 1)):
        with pytest.raises(ValueError):
            source.chunk(start, length)
    Reply.status = 200
    with pytest.raises(ValueError, match="range"):
        source.chunk(5, 3)
    Reply.status = 206
    Reply.headers = {"Content-Range": "bytes 0-2/10"}
    with pytest.raises(ValueError, match="range"):
        source.chunk(5, 3)


def test_selection_is_order_invariant_and_uses_distinct_locations():
    items = []
    for zone in source.ZONES:
        for i in range(10):
            for j in range(2):
                roi = f"ROI_{len(items) // 2:05d}"
                items.append(
                    {
                        "tortilla:id": roi + f"__{j}",
                        "roi_id": roi,
                        "label_type": "high",
                        "equi_zone": zone,
                        "stac:raster_shape": [512, 512],
                        "stac:time_start": 1546300800,
                        "clear_percentage": min(i * 11, 100),
                    }
                )
    for key, value in [
        ("equi_zone", "EU"),
        ("clear_percentage", -1),
        ("label_type", "scribble"),
        ("stac:time_start", 1546300799),
        ("stac:raster_shape", [2000, 2000]),
    ]:
        items.append({**items[0], "tortilla:id": "bad__0", "roi_id": "bad", key: value})
    a = source.select(items)
    assert a == source.select(reversed(items))
    assert len({r["roi_id"] for r in a}) == len(a) == 50
    assert not any(r["roi_id"] == "bad" for r in a)
    with pytest.raises(ValueError, match="locations"):
        source.select(items[2:])


def test_spectral_reorder_and_all_36_crops_are_invertible():
    # Include 0, saturation and arbitrary 16-bit sensor words.
    image = np.random.default_rng(144).integers(0, 65536, (13, 512, 512), dtype=np.uint16)
    image[:, 64, 64] = 0
    image[:, 447, 447] = 65535
    reconstruction = np.empty((13, 384, 384), np.uint16)
    for i, data in zip(range(36), bench.blocks(image), strict=True):
        y, x = divmod(i, 6)
        block = tifffile.imread(io.BytesIO(bench.prefix() + data))
        assert block.dtype == np.uint16
        reconstruction[:, 64 * y : 64 * (y + 1), 64 * x : 64 * (x + 1)] = block.transpose(2, 0, 1)[
            [0, 1, 2, 3, 4, 5, 6, 7, 12, 8, 9, 10, 11]
        ]
    np.testing.assert_array_equal(reconstruction, image[:, 64:448, 64:448])
    with pytest.raises(ValueError):
        list(bench.blocks(image[:-1]))


def test_transfer_report():
    listing = source.PANEL.read_bytes()
    assert (
        source.digest(listing) == "8730ac3388d31e4e6d2024857c33a2d3bab4a00d2b9ec7aa200b0694a13c31ca"
    )
    panel = source.manifest(listing)
    assert sum(int(p["size"]) for p in panel) == 78276620
    counts = Counter((x["zone"], x["bin"]) for x in panel)
    assert len(counts) == 25 and set(counts.values()) == {2}
    raw = (source.PANEL.parent / "transfer.csv").read_bytes()
    verified = report.summary(raw, listing)
    assert verified == json.loads((source.PANEL.parent / "transfer-summary.json").read_bytes())
    for section in ("zone", "clear_bin"):
        parts = list(verified[section].values())
        assert [s["patches"] for s in parts] == [10] * 5
        for key, n in verified["overall"]["bytes"].items():
            assert sum(s["bytes"][key] for s in parts) == n
    for variant in (raw.replace(b"\n0,0,", b"\n1,0,", 1), raw[:-512], raw + raw):
        with pytest.raises(ValueError):
            report.read(variant)


def test_groupwise_repeats_vs_joint_masks(tmp_path):
    from transfer import diagnose

    path = tmp_path / "pixels.raw"
    npgrid = np.arange(4096, dtype="<u2").reshape(64, 64) * 4
    src = np.stack([npgrid] * 13, axis=2)
    src[:, :, diagnose.GROUPS["20m"]] = (
        npgrid[::2, ::2].repeat(2, axis=0).repeat(2, axis=1)[..., None]
    )
    src[:, :, diagnose.GROUPS["60m"]] = 4
    src[0, 0, 2] = 3
    src.tofile(path)
    stats = diagnose.describe(path, 1)
    assert stats["joint"]["compacted_shapes"] == {"64x64": 1}
    assert stats["joint"]["all_values_divisible_by_four"] == 0
    assert stats["20m"]["compacted_shapes"] == {"32x32": 1}
    assert stats["20m"]["all_values_divisible_by_four"] == 1
    assert stats["20m"]["removable_site_fraction"] == 0.75
    assert stats["60m"]["compacted_shapes"] == {"1x1": 1}


def test_diagnostic_record_totals():
    records = json.loads((source.PANEL.parent / "diagnostic.json").read_bytes())
    for sample in records.values():
        for data in sample.values():
            counts = data["compacted_shapes"]
            n = sum(counts.values())
            assert n == data["files"]
            total = sum(
                int(w) * int(h) * c for key, c in counts.items() for w, h in [key.split("x")]
            )
            assert data["removable_site_fraction"] == round(1 - total / (n * 4096), 9)
    assert records["cloudsen12"]["joint"]["compacted_shapes"] == {"64x64": 1800}

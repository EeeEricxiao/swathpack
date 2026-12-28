"""Independent checks on site separation, stream locks and transport boundaries."""

import csv
import json
import math
from collections import Counter
from itertools import combinations

import pytest

from grid.research import images, panel
from transfer import source


def test_locations_are_separate_and_balanced():
    rows = list(csv.DictReader(panel.SITES.read_text("ascii").splitlines()))
    assert len(rows) == 495
    assert len({r["id"].split("__")[0] for r in rows} | panel.prior_ids()) == 545
    assert len({r["id"].split("_")[-1] for r in rows}) == 495
    assert len({(r["cell_x"], r["cell_y"]) for r in rows}) == 495
    angles = [(math.radians(float(r["lat"])), math.radians(float(r["lon"]))) for r in rows]

    def haversine_chord(a, b, c, d):
        s = math.sin((a - c) / 2) ** 2 + math.cos(a) * math.cos(c) * math.sin((b - d) / 2) ** 2
        return 12742 * math.sqrt(s)

    assert min(haversine_chord(*a, *b) for a, b in combinations(angles, 2)) >= 100
    assert [r for split in ("test", "validation", "train") for r in panel.sites(split)] == rows
    for split, count in [("train", 20), ("validation", 3), ("test", 6)]:
        group = [r for r in rows if r["role"] == split]
        zones = ("AF", "AS", "NA", "OC", "SA") if split == "test" else ("AF", "AS", "NA")
        assert {r["id"][11:15] for r in group} == ({"2020"} if split == "test" else {"2019"})
        assert Counter((r["zone"], min(4, int(r["clear"]) // 20)) for r in group) == {
            (zone, bucket): count for zone in zones for bucket in range(5)
        }


def test_prior_group_has_more_than_one_capture():
    history = panel.Separation()
    row = panel.sites("test")[0]
    history.take(row, exclude=True)
    history.take(row, exclude=True)
    assert len(history.centers) == 2
    assert not history.take(row)
    assert len(history.centers) == 2


def test_chord_wraps_across_date_line():
    rows = panel.sites("train")
    history = panel.Separation()
    assert history.take(dict(rows[0], lon=-179.99, lat=10))
    assert not history.take(dict(rows[1], lon=179.99, lat=10))
    assert history.take(dict(rows[1], lon=175, lat=10))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("position", 1),
        ("role", "train"),
        ("zone", "NA"),
        ("clear", -1),
        ("id", "unknown"),
        ("record_bytes", -1),
        ("record_start", 0),
        ("lon", "nan"),
        ("lat", "inf"),
        ("cell_x", 123),
    ],
)
def test_reject_site_edits(field, value):
    data = panel.decode(panel.SITES.read_bytes())
    data[0][field] = value
    with pytest.raises(ValueError):
        panel.validate(panel.encode(data))


def test_bad_index_and_incomplete_manifest():
    with pytest.raises(ValueError, match="index"):
        panel.rebuild(b"bad")
    with pytest.raises(ValueError):
        panel.validate(panel.SITES.read_bytes().rsplit(b"\n", 2)[0])
    with pytest.raises(ValueError):
        panel.validate(b"role,position,id\n")
    with pytest.raises(ValueError, match="missing prior"):
        panel.select([])


def test_prior_and_discovery_hashes():
    split = json.loads((panel.STUDY / "split.json").read_bytes())
    assert split["original_panel_sha256"] == source.digest(source.PANEL.read_bytes())
    assert split["index_sha256"] == source.INDEX_SHA
    ranges = []
    for name, count in [("train", 300), ("validation", 45)]:
        records = images.sources(name)
        assert len(records) == count
        manifest = (images.RECORDS / f"{name}-sources.csv").read_bytes()
        info = json.loads((images.RECORDS / f"{name}-streams.json").read_bytes())
        assert info["sources_sha256"] == source.digest(manifest)
        assert info["chips"] == count * 36
        assert info["samples"] == 53248 and info["header_bytes"] == 196
        ranges.extend(r["sha256"] for r in records)
    assert len(set(ranges)) == 345


def test_wrong_receipt_or_changed_file_is_an_error(tmp_path, monkeypatch):
    row = panel.sites("validation")[0]
    expected = b"II*\x00" + b"a" * 20
    packets = []

    def load(start, count):
        packets.append((start, count))
        return expected

    monkeypatch.setattr(source, "chunk", load)
    monkeypatch.setattr(source, "image_range", lambda record: (210, record))
    receipt = images.derive(tmp_path, row)
    assert packets == [(int(row["record_start"]), int(row["record_bytes"]))]
    assert images.derive(tmp_path, row, resume=True) == receipt
    assert len(packets) == 1
    with pytest.raises(ValueError):
        images.validate(row, dict(receipt, start="1"))
    with pytest.raises(ValueError):
        images.validate(row, dict(receipt, size=row["record_bytes"]))
    with pytest.raises(ValueError):
        images.validate(row, dict(receipt, id="changed"))
    with pytest.raises(ValueError, match="conflicting"):
        images.store(images.path(tmp_path, row), b"changed")
    images.path(tmp_path, row).write_bytes(b"changed")
    with pytest.raises(ValueError, match="wrong source"):
        images.derive(tmp_path, row, resume=True)
    assert len(packets) == 1


def test_test_download_requires_frozen_protocol(tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "STUDY", tmp_path)
    with pytest.raises(ValueError, match="freeze"):
        images.process(tmp_path, "test", "derive")
    with pytest.raises(ValueError, match="unknown"):
        images.process(tmp_path, "../training", "download")
    assert not list(tmp_path.iterdir())

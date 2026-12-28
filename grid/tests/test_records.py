"""Statistical units, model provenance and complete-file accounting."""

import csv
import io
import json
from collections import Counter

import numpy as np
import pytest

from grid.research import images, lock, panel, records, scenes, scores


def test_model_lineage_and_bytewise_repeat():
    lock.check_development()
    assert len(set(records.model_ids().values())) == 12
    assert len(records.METHODS) == 18
    assert scores.overlap("validation") == {"train": 0, "original": 0}
    if lock.FROZEN.exists():
        lock.verify()


def test_compared_costs_include_metadata_and_selection():
    summary = scores.score("validation")
    assert summary["files"] == 1620
    assert summary["metrics"]["full-53"]["bytes"] == 23806154
    assert summary["metrics"]["select"]["bytes"] == 25554059
    assert summary["model_cost"]["first_strict_saving_files_at_mean"] == 88
    summary_path = images.RECORDS / "validation-summary.json"
    assert json.loads(summary_path.read_bytes()) == summary
    with (images.RECORDS / "validation.csv").open("r", encoding="ascii", newline="") as f:
        rows = list(csv.DictReader(f))
    selected = sum(min(int(r[f"{k}_bytes"]) for k in records.CANDIDATES) + 1 for r in rows)
    assert selected == summary["metrics"]["select"]["bytes"]
    assert summary["panels"]["all"]["site_wins_ties_losses"] == [45, 0, 0]


def test_stratified_whole_site_resample_preserves_counts():
    sites = panel.sites("test")
    a = scores.grouped_draws(sites, range(len(sites)), 123, 110)
    assert a.shape == (123, 150)
    assert np.array_equal(a, scores.grouped_draws(sites, range(150), 123, 110))
    assert any(len(set(row)) < 150 for row in a)
    for row in a:
        got = Counter((sites[i]["zone"], sites[i]["bin"]) for i in row)
        assert len(got) == 25 and set(got.values()) == {6}
    assert scores.interval(np.ones(150), np.ones(150) * 2, a) == [0.5, 0.5]
    assert scores.interval(np.ones(150) * 3, np.ones(150) * 2, a) == [-0.5, -0.5]
    with pytest.raises(ValueError):
        scores.grouped_draws(sites, [0, 1, 6], 50, 110)
    with pytest.raises(ValueError):
        scores.interval(np.ones(150), np.zeros(150), a)


def test_contrast_uses_pooled_sizes():
    a = np.array([2, 8])
    b = np.array([1, 19])
    assert scores.contrast(a, b) == 0.5
    assert scores.contrast(b, a) == -1
    assert scores.wins(a, b) == [1, 0, 1]


def test_detect_paired_accounting_errors():
    dataset = {
        name: (images.RECORDS / name).read_bytes()
        for name in [
            "validation.csv",
            "validation-times.csv",
            "validation-joint-conformance.csv",
            "validation-spatial-conformance.csv",
        ]
    }
    for label, field, new in [
        ("validation.csv", "select_bytes", "12345"),
        ("validation.csv", "source_crc32", "00000000"),
        ("validation.csv", "full-53_bytes", "2"),
        ("validation-times.csv", "site", "7"),
        ("validation-times.csv", "select_encode_ns", "100"),
        ("validation-joint-conformance.csv", "shift", "17"),
        ("validation-spatial-conformance.csv", "sha256", "b" * 64),
    ]:
        block = dataset[label].decode("ascii").splitlines()
        columns = block[0].split(",")
        values = block[1].split(",")
        values[columns.index(field)] = new
        block[1] = ",".join(values)
        with pytest.raises(ValueError):
            records.check(
                "validation", {**dataset, label: ("\n".join(block) + "\n").encode("ascii")}
            )


def test_window_counts_and_displaced_square():
    raw = (images.RECORDS / "validation-scenes.csv").read_bytes()
    out = scenes.analyze("validation", raw)
    assert out["scenes"] == 15 and out["calls"] == 300
    assert [p["tiles"] for p in out["windows"]] == [1, 4, 4, 9]
    assert out["windows"][1]["touched_bytes"] == out["windows"][2]["touched_bytes"]
    data = list(csv.DictReader(io.StringIO(raw.decode("ascii"))))
    data[-1]["window_crc32"] = "broken"
    with pytest.raises(ValueError, match="changed"):
        scenes.analyze("validation", panel.encode(data, scenes.DETAILS))


def test_inventory_rejects_drift(tmp_path, monkeypatch):
    fake = tmp_path / "lock.json"
    monkeypatch.setattr(lock, "FROZEN", fake)
    before = lock.snapshot()
    before["files"]["grid/src/lift.rs"] = "0" * 64
    fake.write_bytes(json.dumps(before).encode())
    with pytest.raises(ValueError, match="inventory changed"):
        lock.verify()

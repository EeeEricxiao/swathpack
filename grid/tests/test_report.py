"""Audit the unsealed panels separately from the development inventory."""

import csv
import json
import math
from collections import Counter

import pytest

from grid.research import images, records, scenes, scores
from grid.tools import revisit


def test_new_test_results_are_paired_by_location():
    official = scores.score("test")
    data = (images.RECORDS / "test-summary.json").read_bytes()
    assert data == scores.payload(official)
    assert official["files"] == official["distinct_sources"] == 5400
    assert scores.overlap("test") == dict(train=0, validation=0, original=0)
    with (images.RECORDS / "test.csv").open(encoding="ascii", newline="") as f:
        rows = list(csv.DictReader(f))
    lead = [int(row["full-53_bytes"]) for row in rows]
    selected = [min(int(row[k + "_bytes"]) for k in records.CANDIDATES) + 1 for row in rows]
    losses = Counter(i // 36 for i, (a, b) in enumerate(zip(lead, selected, strict=True)) if a > b)
    assert losses == {30: 1, 125: 9}
    assert sum(lead) == 78719436 and sum(selected) == 84842379
    assert all(sum(lead[i : i + 36]) < sum(selected[i : i + 36]) for i in range(0, len(lead), 36))
    assert official["metrics"]["select"]["file_wins_ties_losses"] == [5390, 0, 10]
    all_sites = official["panels"]["all"]
    assert all_sites["site_wins_ties_losses"] == [150, 0, 0]
    assert all_sites["interval"] == [0.070544756, 0.073818672]
    assert math.isclose(1 - sum(lead) / sum(selected), all_sites["saving"], abs_tol=1e-9)
    costs = official["model_cost"]
    crossover = costs["first_strict_saving_files_at_mean"]
    assert crossover == 84
    gap = sum(selected) - sum(lead)
    assert (crossover - 1) * gap <= len(lead) * costs["bytes"] < crossover * gap
    assert official["two_profile_auto"] == {
        "bytes": sum(lead),
        "grid_chosen": 5400,
        "two_models_bytes": 178556,
    }
    assert sum(official["panels"][k]["sites"] for k in ("seen_zones", "unseen_zones")) == 150


def test_revisit_both_existing_panels():
    old = revisit.run("eurosat")
    new = revisit.run("transfer")
    assert old["files"] == 5139
    assert old["grid_wins"] == old["ties"] == 0
    assert old["auto"] == old["eurosat"] == 116942733
    assert old["grid"] == 176250730
    assert new["files"] == new["grid_wins"] == 1800
    assert new["auto"] == new["grid"] == 27106869
    assert new["eurosat"] == 88127013
    data = (images.RECORDS / "revisit-eurosat.csv").read_bytes()
    with pytest.raises(ValueError):
        revisit.analyze("eurosat", data.replace(b"5c0d796b", b"00000000", 1))
    with pytest.raises(ValueError):
        revisit.analyze("eurosat", data.replace(b"29892", b"00001", 1))


def test_test_window_records():
    data = (images.RECORDS / "test-scenes.csv").read_bytes()
    report = scenes.analyze("test", data)
    assert report["scenes"] == 25 and report["calls"] == 500
    assert report["raw_bytes"] == 25 * 512 * 512 * 26
    assert [x["tiles"] for x in report["windows"]] == [1, 4, 4, 9]
    assert report["windows"][1]["touched_bytes"] == report["windows"][2]["touched_bytes"]
    assert all(x["median_ns"] > 0 for x in report["windows"])


def test_extremes_are_traceable_to_the_raw_records():
    report = json.loads((images.RECORDS / "test-summary.json").read_bytes())
    sizes, _, traces = records.load("test")
    mask_count = losses = 0
    for i, (row, trace) in enumerate(zip(sizes, traces["joint"], strict=True)):
        n, m = int(row["full-53_bytes"]), int(row["select_bytes"])
        all_positions = all(int(trace[k]) == 4096 for k in ("fine", "medium", "coarse"))
        mask_count += all_positions
        if n > m:
            assert all_positions
            losses += 1
        for name in ("best", "worst"):
            index, value = report["file_contrasts"][name]
            if i == index:
                assert math.isclose(1 - n / m, value, abs_tol=1e-9)
    assert mask_count == 151 and losses == 10

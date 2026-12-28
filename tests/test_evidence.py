"""Audit the final reports against the pre-compression source inventory."""

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict

from research import experiment, scores

DIR = scores.RECORDS


def rows(path):
    with path.open("r", encoding="ascii", newline="") as stream:
        yield from csv.DictReader(stream)


def test_independent_reconstruction():
    experiment.verify()
    original = (r for r in rows(DIR.parent / "regions.csv") if r["role"] == "test")
    lengths = rows(DIR / "test.csv")
    independent = rows(DIR / "conformance.csv")
    observed = set()
    total = 0
    for src, sizes, rec in zip(original, lengths, independent, strict=True):
        assert src["id"] == sizes["id"] == rec["id"]
        assert rec["bytes"] == sizes["full-37"]
        assert src["sha256"] == rec["recovered_sha256"]
        packed = rec["packed_sha256"]
        assert re.fullmatch(r"[0-9a-f]{64}", packed)
        assert packed not in observed
        observed.add(packed)
        total += int(rec["bytes"])
    assert len(observed) == 5139 and total == 116942733


def test_held_out_subtotals():
    # Sum the full length table with ordinary integers, independently of NumPy.
    report = json.loads((DIR / "test-summary.json").read_bytes())
    assert report == scores.score("test")
    assert scores.timing() == json.loads((DIR / "timing-summary.json").read_bytes())
    stream = json.loads((DIR / "stream-test.json").read_bytes())
    locations = DIR.parent / "regions.csv"
    assert stream["regions_sha256"] == hashlib.sha256(locations.read_bytes()).hexdigest()
    assert stream["count"] == report["files"]
    cells = defaultdict(Counter)
    classes = defaultdict(Counter)
    methods = report["methods"]
    source = (r for r in rows(locations) if r["role"] == "test")
    for item, row in zip(source, rows(DIR / "test.csv"), strict=True):
        assert item["id"] == row["id"]
        values = {key: int(row[key]) for key in methods}
        cell = item["cell_x"] + "/" + item["cell_y"]
        category = item["member"].split("/")[1]
        cells[cell].update(values)
        classes[category].update(values)
    assert (len(cells), len(classes), len(methods)) == (26, 10, 19)
    for group, totals in (("cells", cells), ("categories", classes)):
        assert set(totals) == set(report[group])
        for key, counts in totals.items():
            assert dict(counts) == report[group][key]["bytes"]
        assert sum(totals.values(), Counter()) == {k: v["bytes"] for k, v in methods.items()}

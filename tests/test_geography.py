"""Synthetic dateline, border, duplicated-array and held-out region controls."""

from dataclasses import replace

import numpy as np
import pytest

from research.geography import PILOTS, Chip, assign, audit, bucket, cell, coordinates


def point(path, x, y):
    return Chip(path, path + "-file", path + "-array", 748, x, y)


def dataset():
    chips = [point(n, 148 + i * 2.0, 45) for i, n in enumerate(sorted(PILOTS))]
    loc = {}
    for i in range(-150, 100, 4):
        loc.setdefault(bucket(*cell(i, 20)), (i, 20))
    assert len(loc) == 3
    chips.extend(point("a/" + role, *coords) for role, coords in loc.items())
    return chips


def boundary(a, b):
    for ix in range(4, 98):
        if bucket(ix, 45) == a and bucket(ix + 1, 45) == b:
            return (ix + 1) * 3 - 180
    raise AssertionError("expected a shared edge")


def test_distance_does_not_wrap_at_dateline():
    pts = coordinates([point("east", 179.999, 0), point("west", -179.999, 0)])
    assert np.linalg.norm(pts[1] - pts[0]) == pytest.approx(222.639, abs=0.01)
    assert cell(-180, -90) == (0, 0)
    with pytest.raises(ValueError):
        cell(float("nan"), 0)


@pytest.mark.parametrize(
    "lower,upper", [("train", "test"), ("train", "validation"), ("validation", "test")]
)
def test_guards_outside_cell_boundary(lower, upper):
    rows = dataset()
    edge = boundary(lower, upper)
    rows += [point("b/left", edge - 0.001, 1), point("b/right", edge + 0.001, 1)]
    rows.sort(key=lambda r: r.path)
    tags = assign(rows)
    assert tags[-2:] == ["near-" + upper, upper]
    audit(rows, tags)
    tags[-2] = lower
    with pytest.raises(ValueError, match="buffer"):
        audit(rows, tags)


def test_pilots_and_duplicated_pixels():
    rows = dataset()
    rows.extend(
        (
            point("x", 148.004, 45),
            replace(rows[-1], path="y"),
            replace(rows[0], path="A.tif", lon=-10),
        )
    )
    rows.sort(key=lambda r: r.path)
    tags = assign(rows)
    assert (
        tags.count("pilot") == 3 and tags.count("duplicate") == 2 and tags.count("near-pilot") == 1
    )
    report = audit(rows, tags)
    assert report["counts"]["test"] == report["counts"]["train"] == 1
    assert min(report["minimum_separation_metres"].values()) > 10000


def test_reject_order_or_missing_inputs():
    rows = sorted(dataset(), key=lambda r: r.path)
    with pytest.raises(ValueError, match="sorted"):
        assign(rows[::-1])
    with pytest.raises(ValueError, match="missing pilot"):
        assign(rows[1:])

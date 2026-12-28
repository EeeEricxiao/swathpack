"""The one-command replay must never advance from an incomplete stage."""

import json

import pytest

from grid.research import export, images, records
from grid.tools import refit


def test_published_lead_can_be_checked_without_training(tmp_path):
    fitted = images.RECORDS / "fit-joint-53.json"
    (tmp_path / "train.json").write_bytes(fitted.read_bytes())
    (tmp_path / "uncalibrated.swn").write_bytes(export.FILES["prior"].read_bytes())
    for k in ("joint-53", "joint-53-repeat"):
        assert refit.check_fit(tmp_path, k, "cuda") == fitted.read_bytes()
    with pytest.raises(ValueError):
        refit.check_fit(tmp_path, "joint-53", "cpu")
    with pytest.raises(ValueError):
        refit.check_fit(tmp_path, "spatial-53", "cuda")
    altered = json.loads(fitted.read_bytes())
    altered["fits"][1]["validation_indices_sha256"] = "0" * 64
    (tmp_path / "train.json").write_text(json.dumps(altered), encoding="utf-8")
    with pytest.raises(ValueError):
        refit.check_fit(tmp_path, "joint-53", "cuda")


def test_each_published_calibration_and_control(tmp_path):
    seen = set()
    for name in refit.ALL:
        base = name.removesuffix("-repeat")
        out = tmp_path / name
        out.mkdir()
        report = (images.RECORDS / f"calibration-{base}.json").read_bytes()
        fit = (images.RECORDS / f"fit-{base}.json").read_bytes()
        (out / "calibration.json").write_bytes(report)
        for key, variant in refit.paths(name).items():
            seen.add(key)
            if variant:
                (out / (variant + ".swn")).write_bytes(export.FILES[key].read_bytes())
        assert all(refit.check_tables(out, name, fit).values())
        (out / "full.swn").write_bytes(export.FILES["prior"].read_bytes())
        with pytest.raises(ValueError):
            refit.check_tables(out, name, fit)
    assert seen == set(export.FILES)


def test_staging_recovers_and_checks_existing_data(tmp_path):
    dest = tmp_path / "stage"

    def prepare(path):
        path.mkdir()
        (path / "observations").write_bytes(b"ok")

    def check(path):
        if (path / "observations").read_bytes() != b"ok":
            raise ValueError("bad data")

    def fail(path):
        raise RuntimeError("injected interruption")

    with pytest.raises(RuntimeError):
        refit.stage(dest, prepare, fail)
    with pytest.raises(RuntimeError):
        refit.stage(dest, fail, check)
    assert not list(tmp_path.iterdir())
    refit.stage(dest, prepare, check)
    refit.stage(dest, fail, check)
    (dest / "observations").write_bytes(b"changed")
    with pytest.raises(ValueError, match="bad data"):
        refit.stage(dest, prepare, check)
    assert (dest / "observations").read_bytes() == b"changed"


def test_feature_cache_has_to_match_inventory(tmp_path, monkeypatch):
    def specification(mode, role):
        yield "0.bin", 2, records.sha(b"ab")

    monkeypatch.setattr(refit, "feature_specs", specification)
    with pytest.raises(ValueError):
        refit.check_features(tmp_path, "joint", "train")
    file = tmp_path / "0.bin"
    file.write_bytes(b"xx")
    with pytest.raises(ValueError):
        refit.check_features(tmp_path, "joint", "train")
    file.write_bytes(b"ab")
    refit.check_features(tmp_path, "joint", "train")
    (tmp_path / "other").touch()
    with pytest.raises(ValueError):
        refit.check_features(tmp_path, "joint", "train")


def test_plan_matches_the_designated_training_split():
    assert set(refit.DRAW) == {"train", "validation"}
    for role in refit.DRAW:
        for mode in ("joint", "spatial"):
            sizes = list(refit.feature_specs(mode, role))
            assert len(sizes) == 4 and all(n % 76 == 0 and n > 0 for _, n, _ in sizes)
    with pytest.raises(ValueError):
        list(refit.feature_specs("joint", "test"))
    with pytest.raises(ValueError):
        refit.info("joint-53b")
    assert refit.info("joint-53-repeat") == refit.info("joint-53")

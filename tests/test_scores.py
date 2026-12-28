import csv
import hashlib
import io
import json

import numpy as np
import pytest

from research import experiment, layout, scores


def test_paired_cluster_bootstrap():
    # Uneven group sizes make pooling chip-level percentages wrong.
    values = np.array([[4, 8, 8], [100, 90, 60], [5, 15, 10], [7, 8, 30]])
    keys = [(3, 6), (5, 4), (3, 6), (5, 4)]
    assert list(scores.groups(keys)) == [(3, 6), (5, 4)]
    grouped = scores.clusters(values, scores.groups(keys))
    assert grouped.tolist() == [[9, 23, 18], [107, 98, 90]]
    boundaries = scores.bootstrap(grouped, draws=2000)
    np.testing.assert_allclose(boundaries, [[1 - 107 / 98, 1 - 9 / 23], [1 - 107 / 90, 1 - 9 / 18]])
    replicated = scores.bootstrap(grouped, draws=2000)
    np.testing.assert_array_equal(boundaries, replicated)
    with pytest.raises(ValueError):
        scores.bootstrap(grouped[:1])


def test_safe_measurements():
    chips = [
        scores.Chip(1, (1, 1), "a"),
        scores.Chip(11, (1, 1), "a"),
        scores.Chip(21, (1, 2), "b"),
    ]
    values = np.asarray([[2000, 2300, 2400], [5400, 5900, 5800], [8100, 7200, 8300]])
    keys = [scores.LEAD, scores.STANDARD, scores.PRIMARY]
    data = scores.summary(chips, values, keys)
    assert data["categories"]["a"]["count"] == 2
    assert data["cells"]["1/1"]["bytes"][scores.LEAD] == 7400
    assert data["break_even_at_mean_sizes_vs_jxl"] is None
    jxl = data["methods"][scores.STANDARD]
    assert jxl["worst_file_id"] == 21
    assert jxl["saving"] == pytest.approx(1 - 15500 / 15400)
    assert jxl["files_smaller_equal_larger"] == [2, 0, 1]
    assert jxl["cells_smaller_equal_larger"] == [1, 0, 1]
    assert data["saving_charged_once_vs_lift_jxl"] == pytest.approx(
        1 - (15500 + 84332) / (16500 + 1280)
    )
    assert data["lead_charged_once"] == 15500 + 84332


def test_measured_table_structure():
    chips = [scores.Chip(45, (1, 1), "a"), scores.Chip(47, (1, 2), "b")]
    keys = [scores.LEAD]
    header = ",".join(scores.fields(keys)) + "\n"
    data = "45,c0010000,19200,aaaabbbc\n47,11111111,19000,00000123\n"

    def read(raw):
        return scores.read_lengths(io.StringIO(header + raw), chips, keys)

    assert read(data).tolist() == [[19200], [19000]]
    for bad in (
        "",
        data * 2,
        data.replace("45,", "44,"),
        data.replace("aaa", "ggg"),
        data.replace("19200", "120"),
        data.replace("19000", "9999999"),
        data.replace("19200", "-2"),
    ):
        with pytest.raises(ValueError):
            read(bad)


def test_reject_swapped_native_or_external_rows(tmp_path):
    a = tmp_path / "report.csv"
    columns = ",".join(experiment.COLUMNS) + "\n"
    a.write_text(columns + "0,77777777,deca0000,88888888,1000,208,400,500\n", encoding="ascii")
    assert len(list(experiment.native_rows(a, {4: "77777777"}, "deca0000"))) == 1
    for sources, model in (({4: "77777770"}, "deca0000"), ({4: "77777777"}, "bad"), ({}, "bad")):
        with pytest.raises(ValueError):
            list(experiment.native_rows(a, sources, model))
    names = ["codec"]
    a.write_text(",".join(scores.fields(names)) + "\n5,11111111,21000,11000000\n", encoding="ascii")
    assert list(experiment.external_rows(a, {5: "11111111"}, names)) == [["21000", "11000000"]]
    with pytest.raises(ValueError):
        list(experiment.external_rows(a, {6: "11111111"}, names))


def test_timing_order_and_units(tmp_path):
    chips = [scores.Chip(i, (1, i), "a") for i in range(18)]
    panel = scores.panel(chips)
    lengths = [
        dict(
            id=i,
            source_crc32="deadbeef",
            **{scores.LEAD: "2010", scores.LEAD + "-crc32": "12345678"},
        )
        for i in panel
    ]
    path = tmp_path / "timing.csv"

    def write(ids):
        with path.open("w", encoding="ascii", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["repeat", "id", "source_crc32", "packed_crc32", "bytes", "encode_ns", "decode_ns"]
            )
            for r in range(scores.REPEATS):
                for i in ids:
                    writer.writerow([r + 1, i, "deadbeef", "12345678", 2010, 1_000_000, 2_000_000])

    write(panel)
    result = scores.speed(path, chips, lengths)
    assert result["decode"]["median_ms"] == 2
    assert result["encode"]["p95_ms"] == 1
    assert result["decode"]["million_samples_per_second"] == pytest.approx(26.624)
    assert result["encode"]["MiB_per_second"] == pytest.approx(107244 * 1000 / 2**20)
    write(panel[::-1])
    with pytest.raises(ValueError):
        scores.speed(path, chips, lengths)


def test_three_quantized_fits_and_checkpoints():
    checks = scores.model_crcs()
    assert len(checks) == 8
    for seed in (37, 83, 149):

        def record(name, seed=seed):
            return json.loads((scores.RECORDS / f"{name}-{seed}.json").read_bytes())

        fit, cal = record("fit"), record("calibration")
        assert fit["plan"]["seed"] == seed
        bank, nets, tables = layout.parse(scores.MODELS[f"full-{seed}"].read_bytes())
        assert fit["bank_sha256"] == hashlib.sha256(layout.encode_bank(bank)).hexdigest()
        assert fit["uncalibrated_sha256"] == cal["uncalibrated_sha256"]
        count = 0
        for i, (history, net, features) in enumerate(
            zip(fit["fits"], nets, cal["features"], strict=True)
        ):
            assert history["group"] == features["group"] == i
            assert history["seed"] == 4 * seed + i
            assert history["updates"] == 13_312
            assert len(history["curve"]) == 13
            assert history["train_sha256"] == features["train_sha256"]
            assert history["train_rows"] == features["rows"]
            count += features["rows"]
            assert history["integer_sha256"] == hashlib.sha256(net.encode()).hexdigest()
            candidates = [(p["validation"], p["step"]) for p in history["curve"] if p["quantized"]]
            assert (history["best_validation"], history["best_step"]) == min(candidates)
        assert count == cal["profiles"]["full"]["symbols"] == 105373416
        assert (
            hashlib.sha256(tables.tobytes()).hexdigest()
            == cal["profiles"]["full"]["frequencies_sha256"]
        )
    repeat = json.loads((scores.RECORDS / "repeat-37.json").read_bytes())
    assert layout.sha(scores.RECORDS / "fit-37.json") == repeat["train.json"]
    assert layout.sha(scores.MODELS[scores.LEAD]) == repeat["deployed/full.swn"]
    assert layout.sha(scores.MODELS["uncalibrated-37"]) == repeat["uncalibrated.swn"]


def test_selection_and_development_report():
    summary = scores.score("validation")
    assert summary == json.loads((scores.RECORDS / "validation-summary.json").read_bytes())
    assert len(summary["methods"]) == 19 and summary["primary"] == "lift-jxl"
    locked = json.loads((scores.RECORDS / "tune.json").read_bytes())
    by_id = {k: i for i, k in enumerate(locked["ids"])}
    reproduced = 0
    with (scores.RECORDS / "validation.csv").open(encoding="ascii", newline="") as f:
        for row in csv.DictReader(f):
            if int(row["id"]) not in by_id:
                continue
            for name in scores.competitors():
                assert int(row[name]) == locked["bytes"][name][by_id[int(row["id"])]]
            reproduced += 1
    assert reproduced == 256


def test_native_signed_little_endian():
    # Quantized weights and scale head biases have identical interpretation
    # across the export, Python specification and Rust inference.
    lead = layout.parse(scores.MODELS["full-37"].read_bytes())
    prior = layout.parse(scores.MODELS["uncalibrated-37"].read_bytes())
    assert np.array_equal(lead[0], prior[0])
    assert [n.encode() for n in lead[1]] == [n.encode() for n in prior[1]]
    assert not np.array_equal(lead[2], prior[2])
    for key, j in [("location-37", 0), ("scale-37", 1)]:
        ablation = layout.parse(scores.MODELS[key].read_bytes())
        for original, partial in zip(lead[1], ablation[1], strict=True):
            for base, modified in zip(original.layers[-1], partial.layers[-1], strict=True):
                assert np.array_equal(base[j], modified[j])
            assert (partial.layers[-1][0][1 - j] == 0).all()

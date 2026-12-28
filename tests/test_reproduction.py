"""Check the documented decoding example and the portable replay driver."""

import json
import struct
import sys

import numpy as np
import pytest

from research import ans, reference
from tools import reproduce


def test_first_event_in_format():
    spec = (reproduce.ROOT / "FORMAT.md").read_text(encoding="utf-8").replace(",", "")
    stream = (reproduce.ROOT / "tests/vectors/row.swp").read_bytes()
    model = reference.Decoder(reference.MODEL.read_bytes())
    assert len(stream) == 228 and stream[44] == 0x80
    assert struct.unpack_from("<I", stream, 45) == (418579842,)
    feature = reference.raster([[0] * 23], [], 0, 0, 2)
    assert feature == (0, 11, [0] * 36 + [60, -120, 96, 96, 64, 64])
    z = np.asarray(feature[2] + [96, 0, 0, 0, 0, 0], dtype=np.int32)
    for (w, b), shift in zip(model.networks[0], (8, 7, 0), strict=True):
        z = w @ z + b
        if shift:
            z = np.clip((z + 2 ** (shift - 1)) >> shift, 0, 127)
    assert z.tolist() == [1678, -1937]
    ctx = model.predict(0, 0, feature)
    assert ctx == ans.Context(120, 1, 1678, 8)
    reader = ans.Reader(model.cdf, stream[45:])
    assert reader.state % 32768 == 1410
    assert model.cdf[120][25:27] == [1063, 1613]
    assert reader.read(ctx) == 10
    assert (reader.state, reader.index) == (1798668280, 6)
    assert ans.event(ctx, 10) == ans.Event(120, 25, 8, 252)
    assert struct.unpack_from("<H", model.unpack(stream), 20) == (10,)
    for number in (418579842, 1678, 1937, 13424, 1410, 1063, 1613, 7026047, 1798668280):
        assert str(number) in spec


def test_reproduction_dry_run_keeps_records_separate(tmp_path, monkeypatch, capsys):
    root = tmp_path / "new run"
    monkeypatch.setattr(
        sys, "argv", ["reproduce", *reproduce.ACTIONS, "--work", str(root), "--show"]
    )
    reproduce.main()
    text = capsys.readouterr().out
    assert not root.exists()
    for token in (
        "research.experiment verify",
        "research.audit_split",
        "research.train",
        "research.calibration",
        "research.measure",
        "research.matched",
        "transfer.bench",
    ):
        assert token in text
    assert "research.experiment freeze" not in text
    assert text.index("research.experiment holdout") > text.index("external-validation.csv")
    assert text.index("external-test.csv") > text.index("research.experiment holdout")
    assert text.index("research.experiment reference") > text.index("research.experiment timing")


def test_reproduction_refuses_unverified_stream(tmp_path, monkeypatch):
    fake = tmp_path / "streams" / "validation"
    fake.mkdir(parents=True)
    (fake / "headers.bin").write_bytes(b"invalid")
    monkeypatch.setattr(sys, "argv", ["reproduce", "tune", "--work", str(tmp_path)])
    monkeypatch.setattr(reproduce.Run, "module", lambda *args: None)
    with pytest.raises(ValueError, match="manifest"):
        reproduce.main()
    assert not (tmp_path / "records").exists()


def test_leave_one_cell_out_and_two_largest():
    data = json.loads((reproduce.RECORDS / "test-summary.json").read_bytes())
    cells = sorted(data["cells"].values(), key=lambda d: d["count"])

    def gain(rows):
        def total(key):
            return sum(row["bytes"][key] for row in rows)

        return round(100 * (1 - total("full-37") / total("lift-jxl")), 2)

    gains = [gain(cells[:i] + cells[i + 1 :]) for i in range(len(cells))]
    assert min(gains) == 14 and max(gains) == 14.25
    assert sum(c["count"] for c in cells[-2:]) == 2200
    assert gain(cells[:-2]) == 13.99

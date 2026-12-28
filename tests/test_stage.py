import hashlib
import io
import zipfile

import pytest

from research import stage
from research.geography import PIXEL_BYTES, bucket


def fixture(monkeypatch):
    items = ["id,member,cell_x,cell_y,role,prefix,sha256,pixels_sha256"]
    buf = io.BytesIO()
    counts = {}
    with zipfile.ZipFile(buf, "w") as z:
        for j, role in enumerate(["train", "validation", "test"]):
            data = bytes([j + 1]) * (10 + j + PIXEL_BYTES)
            i = next(ix for ix in range(120) if bucket(ix, 60) == role)
            counts[role] = 1
            path = f"S/{j}.tif"
            z.writestr(path, data)
            digest = hashlib.sha256(data).hexdigest()
            pix = hashlib.sha256(data[10 + j :]).hexdigest()
            items.append(f"{j},{path},{i},60,{role},{10 + j},{digest},{pix}")
    raw = ("\n".join(items) + "\n").encode("ascii")
    info = {"format": 1, "counts": counts, "regions_sha256": hashlib.sha256(raw).hexdigest()}
    monkeypatch.setattr(stage, "COUNT", 3)
    return raw, info, buf


def test_exact_two_stream_staging(tmp_path, monkeypatch):
    raw, info, buf = fixture(monkeypatch)
    table = stage.manifest(raw, info)
    monkeypatch.setattr(stage, "load", lambda: (info, table))
    with zipfile.ZipFile(buf) as z:
        for role in ["train", "validation"]:
            r = stage.stage(z, table, role, tmp_path, info)
            assert r["count"] == 1
            [(item, data)] = stage.read_stream(tmp_path, role)
            assert data == z.read(item.member) and item.role == role
            with pytest.raises(FileExistsError):
                stage.stage(z, table, role, tmp_path, info)
    assert not (tmp_path / "test").exists()
    path = tmp_path / "train" / "pixels.raw"
    path.write_bytes(b"x" * PIXEL_BYTES)
    with pytest.raises(ValueError, match="wrong original bytes"):
        list(stage.read_stream(tmp_path, "train"))


def test_changed_membership(monkeypatch):
    raw, info, _ = fixture(monkeypatch)
    broken = raw.replace(b"train", b"test")
    with pytest.raises(ValueError, match="membership list"):
        stage.manifest(broken, info)
    info["regions_sha256"] = hashlib.sha256(broken).hexdigest()
    with pytest.raises(ValueError, match="membership violation"):
        stage.manifest(broken, info)

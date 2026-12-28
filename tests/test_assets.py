"""Simulate interrupted downloads, including a server ignoring Range."""

import hashlib
import io

import pytest

from research import assets

DATA = bytes(range(128))


class Reply(io.BytesIO):
    def __init__(self, content, span, status=206):
        super().__init__(content)
        self.status = status
        self.span = span

    def getheader(self, key, fallback):
        assert key == "Content-Range"
        return self.span


@pytest.fixture()
def target(tmp_path, monkeypatch):
    monkeypatch.setattr(assets, "SIZE", len(DATA))
    monkeypatch.setattr(assets, "SHA256", hashlib.sha256(DATA).hexdigest())
    monkeypatch.setattr(
        assets, "PUBLISHED_MD5", hashlib.md5(DATA, usedforsecurity=False).hexdigest()
    )

    def error(*args, **kwargs):
        pytest.fail("unexpected network access")

    monkeypatch.setattr(assets.urllib.request, "urlopen", error)
    return tmp_path / "demo.zip"


def test_default_offline_and_invalid_existing_file(target):
    with pytest.raises(FileNotFoundError):
        assets.acquire(target)
    target.write_bytes(DATA[::-1])
    with pytest.raises(ValueError, match="Zenodo"):
        assets.acquire(target, download=True)
    assert target.read_bytes() == DATA[::-1]


@pytest.mark.parametrize("prefix", [0, 7, 128])
def test_range_resume(target, monkeypatch, prefix):
    part = target.with_suffix(".zip.part")
    part.write_bytes(DATA[:prefix])
    spans = []

    def reply(req, **kwargs):
        a, last = map(int, req.get_header("Range")[6:].split("-"))
        b = min(a + 17, last + 1)
        spans.append((a, b))
        return Reply(DATA[a:b], f"bytes {a}-{b - 1}/{len(DATA)}")

    monkeypatch.setattr(assets.urllib.request, "urlopen", reply)
    digest = assets.acquire(target, download=True)
    assert digest == assets.SHA256 and target.read_bytes() == DATA
    assert not part.exists()
    assert sum(b - a for a, b in spans) == len(DATA) - prefix
    assert assets.acquire(target) == digest


@pytest.mark.parametrize(
    "status,span",
    [(200, ""), (206, "bytes 0-127/128"), (206, "bytes 8-72/72"), (206, "bytes 8-999/128")],
)
def test_resume_requires_correct_position(target, monkeypatch, status, span):
    part = target.with_suffix(".zip.part")
    part.write_bytes(DATA[:8])
    monkeypatch.setattr(assets.urllib.request, "urlopen", lambda *a, **k: Reply(DATA, span, status))
    with pytest.raises(ValueError):
        assets.acquire(target, download=True)
    assert not target.exists()
    assert part.read_bytes() == DATA[:8]


def test_interrupted_fetch(target, monkeypatch):
    replies = iter((Reply(DATA[:13], "", 200), Reply(DATA[13:], "bytes 13-127/128")))
    monkeypatch.setattr(assets.urllib.request, "urlopen", lambda *a, **k: next(replies))
    with pytest.raises(OSError, match="early EOF"):
        assets.acquire(target, download=True)
    assert not target.exists()
    assert assets.acquire(target, download=True) == assets.SHA256


def test_sha_and_no_clobber(target, monkeypatch):
    target.write_bytes(DATA)
    monkeypatch.setattr(assets, "SHA256", "0" * 64)
    with pytest.raises(ValueError, match="digest"):
        assets.acquire(target, download=True)
    assert target.read_bytes() == DATA


def test_transport_retry_is_bounded(target, monkeypatch):
    sleeps = []
    monkeypatch.setattr(assets.time, "sleep", sleeps.append)

    def down(*args, **kwargs):
        raise assets.urllib.error.URLError("connection lost")

    monkeypatch.setattr(assets.urllib.request, "urlopen", down)
    with pytest.raises(assets.urllib.error.URLError):
        assets.resume(target, attempts=3)
    assert sleeps == [2, 4]
    assert not target.exists()


def test_no_retry_on_certificate_failure(target, monkeypatch):
    def cert(*args, **kwargs):
        raise assets.urllib.error.URLError(assets.ssl.SSLCertVerificationError())

    monkeypatch.setattr(assets.urllib.request, "urlopen", cert)
    monkeypatch.setattr(assets.time, "sleep", lambda _: pytest.fail("unexpected retry"))
    with pytest.raises(assets.urllib.error.URLError):
        assets.acquire(target, download=True)

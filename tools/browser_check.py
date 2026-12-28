"""End-to-end checks of file and optional deployed versions of the lab."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "web" / "samples"
MANIFEST = json.loads((SAMPLES / "manifest.json").read_bytes())
PAGES = "https://eeeericxiao.github.io/swathpack/"


def download(page, selector, extension):
    with page.expect_download() as event:
        page.locator(selector).click()
    item = event.value
    assert item.suggested_filename.startswith("swathpack-")
    assert item.suggested_filename.endswith(extension)
    data = item.path().read_bytes()
    item.delete()
    return data


def select_file(page, name, raw):
    page.locator("#picker").set_input_files(
        {"name": name, "mimeType": "application/octet-stream", "buffer": raw}
    )


def await_file(page, name):
    expect(page.locator("#sourceName")).to_have_text(name, timeout=15000)
    expect(page.locator("#console")).to_have_attribute("aria-busy", "false", timeout=15000)
    expect(page.locator("#alert")).to_be_hidden()
    expect(page.locator("#savePlain")).to_be_enabled()
    expect(page.locator("#prediction")).not_to_have_text("…")


def layout(page, width):
    page.set_viewport_size({"width": width, "height": 870})
    expect(page.locator("body")).to_be_visible()
    # Let ResizeObserver fit the canvas to the new CSS grid before measuring.
    page.evaluate(
        "() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => done())))"
    )
    size = page.evaluate("""()=>{
      const ids=['body','.heading','.console','.imager','.measures','.spectrum','.values',
                 '.actions','.modes','.picks','.compareHeader','#rates','.legend'];
      return ids.filter(k=>{const el=document.querySelector(k);return el&&el.clientWidth>0&&el.scrollWidth>el.clientWidth+1});
    }""")
    assert not size, (width, size)


def pixels_and_downloads(page, snapshot):
    await_file(page, MANIFEST["river"]["name"])
    loc = page.locator
    expect(loc("#ratio")).to_have_text("4.44×")
    expect(loc("#value")).to_have_text("563")
    expect(loc("#prediction")).to_have_text("558.25")
    expect(loc("#surprise")).to_have_text("5.68")
    expect(loc("#spectrum button")).to_have_count(13)
    if snapshot:
        page.screenshot(path=str(snapshot), animations="disabled", full_page=False)
    # Clicks, keyboards and actual pixel buffers must agree.
    loc("#imageFrame").focus()
    page.keyboard.press("ArrowLeft")
    expect(loc("#coord")).to_have_text("X 31 / Y 32")
    page.keyboard.press("Shift+ArrowUp")
    expect(loc("#coord")).to_have_text("X 31 / Y 24")
    loc("#imageFrame").click(position={"x": 1, "y": 1})
    expect(loc("#coord")).to_have_text("X 0 / Y 0")
    fingerprints = set()
    for mode in ["rgb", "nir", "mono", "cost"]:
        loc(f'button[data-view="{mode}"]').click()
        expect(loc("#loading")).to_be_hidden()
        view = loc("#image").evaluate("c=>c.toDataURL()")
        assert len(view) > 100
        fingerprints.add(hashlib.sha256(view.encode()).hexdigest())
    assert len(fingerprints) == 4
    loc("#spectrum button").last.click()
    expect(loc("#band")).to_have_value("12")
    expect(loc("#colors")).to_contain_text("B8A")
    loc("#band").select_option("3")
    loc("button[data-view=rgb]").click()
    loc("#accounting summary").click()
    expect(loc("#layoutInfo")).to_contain_text("78770928")
    loc("#accounting summary").click()
    for key, entry in MANIFEST.items():
        if key != "river":
            loc(f'button[data-key="{key}"]').click()
        await_file(page, entry["name"])
        encoded = download(page, "#savePacked", ".swp")
        assert encoded == (SAMPLES / f"{key}.swp").read_bytes()
        restored = download(page, "#savePlain", ".tif")
        assert hashlib.sha256(restored).hexdigest() == entry["original_sha256"]
    return encoded, restored


def upload_and_recover(page, encoded, restored):
    loc = page.locator
    # Use only the public fixture for this test, including against Pages.
    select_file(page, "original.tiff", restored)
    await_file(page, "original.tiff")
    expect(loc("#recovery")).to_have_text("Byte-identical")
    assert download(page, "#savePacked", ".swp") == encoded
    assert download(page, "#savePlain", ".tif") == restored
    select_file(page, "archive.swp", encoded)
    await_file(page, "archive.swp")
    expect(loc("#recovery")).to_have_text("Checksums passed")
    assert download(page, "#savePlain", ".tif") == restored
    select_file(page, "damaged.swp", encoded[:-1] + bytes([encoded[-1] ^ 1]))
    expect(loc("#alert")).to_contain_text("verification")
    expect(loc("#sourceName")).to_have_text("archive.swp")
    assert download(page, "#savePlain", ".tif") == restored
    select_file(page, "wrong.tif", bytes(33))
    expect(loc("#alert")).to_contain_text("Unsupported TIFF")
    select_file(page, "oversize.raw", bytes(8 * 1024 * 1024 + 26))
    expect(loc("#alert")).to_contain_text("8 MiB")
    select_file(page, "broken.raw", bytes(109))
    expect(loc("#alert")).to_contain_text("width")
    raw = restored[748:]
    select_file(page, "raster.raw", raw)
    expect(loc("#rawDialog")).to_be_visible()
    loc("#rawWidth").fill("15")
    expect(loc("#rawOpen")).to_be_disabled()
    loc("#rawWidth").fill("64")
    expect(loc("#rawOpen")).to_be_enabled()
    loc("#rawOpen").click()
    await_file(page, "raster.raw")
    assert download(page, "#savePlain", ".raw") == raw
    assert struct.unpack_from("<4I", download(page, "#savePacked", ".swp"), 12) == (64, 64, 0, 0)
    # Exercise non-square partial tiles, repeated lines and a literal.
    for name in ["corners", "literal"]:
        data = (ROOT / f"tests/vectors/{name}.swp").read_bytes()
        select_file(page, f"{name}.swp", data)
        await_file(page, f"{name}.swp")
        loc("button[data-view=cost]").click()
        expect(loc("#loading")).to_be_hidden()
        if name == "corners":
            expect(loc("#network")).to_have_text("Exact repeat")
            loc("#imageFrame").focus()
            for _ in range(6):
                page.keyboard.press("Shift+ArrowDown")
                page.keyboard.press("Shift+ArrowRight")
            expect(loc("#coord")).to_have_text("X 66 / Y 72")
            loc("#accounting summary").click()
            expect(loc("#layoutInfo")).to_contain_text("1 / 1")
            loc("#accounting summary").click()
        else:
            expect(loc("#explain")).to_contain_text("Literal tile")
        assert download(page, "#savePacked", ".swp") == data
    # Fire multiple selections without waiting for the first worker.
    page.evaluate("""()=>['river','junction','city','fields'].forEach(
        key=>document.querySelector('button[data-key="'+key+'"]').click())""")
    await_file(page, MANIFEST["fields"]["name"])
    expect(loc("#choices [aria-pressed=true]")).to_have_text("Fields")
    loc("button[data-view=rgb]").click()


def localization_and_evidence(page):
    loc = page.locator
    for width in (320, 375, 430, 768, 900, 1280):
        layout(page, width)
    loc("#language").click()
    expect(loc("html")).to_have_attribute("lang", "zh-Hans")
    expect(loc("#recovery")).to_have_text("逐字节一致")
    expect(loc("#openFile")).to_have_text("打开文件")
    loc("#evidenceLink").click()
    expect(loc("#evidencePage")).to_be_visible()
    expect(loc("#headline")).to_contain_text("14.18%")
    expect(loc("#rates li")).to_have_count(19)
    expect(loc("#subset option")).to_have_count(37)
    expect(loc('#rates [data-method="full-37"] b')).to_have_text("3.419")
    loc("#unit").select_option("bytes")
    expect(loc('#rates [data-method="full-37"] b')).to_have_text("116,942,733")
    loc("#subset").select_option("cat:Forest")
    expect(loc("#tableIntro")).to_contain_text("561")
    for width in (320, 390, 768, 970, 1350):
        layout(page, width)
    loc("#language").click()
    expect(loc("#subset")).to_have_value("cat:Forest")
    expect(loc("#tableIntro")).to_contain_text("561 files")
    loc("#subset").select_option(index=12)
    expect(loc("#tableIntro")).to_have_text(re.compile(r".+files?\..+"))
    loc("#cloudTab").click()
    expect(loc("#headline")).to_contain_text("2.78×")
    expect(loc("#rates li")).to_have_count(6)
    expect(loc("#subset option")).to_have_count(61)
    expect(loc("#recordsLink")).to_have_attribute("href", re.compile(r".+/transfer\.csv$"))
    expect(loc('#rates [data-method="full-37"] b')).to_have_text("88,127,013")
    loc("#unit").select_option("bits")
    expect(loc('#rates [data-method="jpegxl-vertical-9"] b')).to_have_text("2.642")
    for key, count in [("zone:AS", 360), ("clear:3", 360), ("patch:49", 36)]:
        loc("#subset").select_option(key)
        expect(loc("#tableIntro")).to_contain_text(f"{count} files.")
    for width in (320, 390, 960, 1350):
        layout(page, width)
    loc("#language").click()
    expect(loc("#subset")).to_have_value("patch:49")
    expect(loc("#tableIntro")).to_contain_text("36 个文件")
    expect(loc("#benchmarkNotes")).to_contain_text("69.74%")
    layout(page, 320)
    loc("#language").click()
    loc("#euroTab").click()
    expect(loc("#rates li")).to_have_count(19)
    expect(loc("#subset")).to_have_value("all")
    loc("#labLink").click()
    await_file(page, MANIFEST["fields"]["name"])
    layout(page, 390)
    loc("#language").click()
    expect(loc("html")).to_have_attribute("lang", "zh-Hans")
    for width in (320, 390, 600, 880, 1024, 1440):
        layout(page, width)
    expect(loc("#band")).to_have_value("3")
    loc("#supported summary").click()
    expect(loc("#supported p").first).to_be_visible()


def check(engine, url, snapshot):
    with sync_playwright() as pw:
        kwargs = {"headless": True}
        if engine == "chrome":
            browser = pw.chromium.launch(
                channel="chrome",
                args=["--disable-background-networking", "--disable-gpu"],
                **kwargs,
            )
        else:
            browser = getattr(pw, engine).launch(**kwargs)
        try:
            page = browser.new_page(
                locale="en-US", viewport={"width": 1360, "height": 904}, accept_downloads=True
            )
            page.set_default_timeout(9000)
            errors = []
            unexpected = []
            page.on("pageerror", lambda e: errors.append(str(e)))

            def keep_local(route):
                request = route.request
                if (
                    url.startswith("https:")
                    and request.is_navigation_request()
                    and request.url.split("?")[0] == url
                ):
                    return route.continue_()
                unexpected.append((request.method, request.url[:140]))
                return route.abort()

            page.route(re.compile("^https?://"), keep_local)
            page.goto(url + "?lang=en")
            packed, plain = pixels_and_downloads(page, snapshot)
            upload_and_recover(page, packed, plain)
            localization_and_evidence(page)
            page.goto(url + "?lang=zh#evidence")
            expect(page.locator("#evidencePage")).to_be_visible()
            assert page.evaluate("()=>window.scrollY") < 2
            assert not errors, errors
            assert not unexpected, unexpected
            print(
                engine,
                browser.version,
                "file equality, keyboard, timing-independent controls, invalid files, responsive views and network checks passed",
                flush=True,
            )
        finally:
            browser.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", choices=("chrome", "chromium", "firefox", "webkit"))
    p.add_argument("--deployed", action="store_true")
    p.add_argument("--snapshot", type=Path)
    a = p.parse_args()
    check(a.engine, PAGES if a.deployed else (ROOT / "docs/index.html").as_uri(), a.snapshot)


if __name__ == "__main__":
    main()

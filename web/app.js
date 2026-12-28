(() => {
  "use strict";
  const $ = (key) => document.getElementById(key);
  const el = (tag, text) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = String(text);
    return node;
  };
  const txt = (id, text) => ($(id).textContent = text);
  const bundle = JSON.parse($("records").textContent);
  const query = new URLSearchParams(location.search);
  let chinese = query.has("lang")
    ? query.get("lang") === "zh"
    : navigator.language.toLowerCase().startsWith("zh");
  const t = (en, zh) => (chinese ? zh : en);
  const fmt = (v, digits = 0) =>
    v.toLocaleString(chinese ? "zh-CN" : "en-US", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });
  const pct = (ratio) => fmt(100 * ratio, 2) + "%";
  const hex = (n) => n.toString(16).padStart(8, "0").toUpperCase();
  const bytes = (data) => Uint8Array.from(atob(data), (ch) => ch.charCodeAt(0));
  const codes = [
    "B01",
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B09",
    "B10",
    "B11",
    "B12",
    "B8A",
  ];
  const bandNames = () =>
    t(
      [
        "Coastal",
        "Blue",
        "Green",
        "Red",
        "Red edge 1",
        "Red edge 2",
        "Red edge 3",
        "Near IR",
        "Water vapor",
        "Cirrus",
        "SWIR 1",
        "SWIR 2",
        "Narrow NIR",
      ],
      [
        "海岸",
        "蓝光",
        "绿光",
        "红光",
        "红边 1",
        "红边 2",
        "红边 3",
        "近红外",
        "水汽",
        "卷云",
        "短波红外 1",
        "短波红外 2",
        "窄近红外",
      ],
    );
  const networks = () =>
    current?.profile === 2
      ? t(
          [
            "Green",
            "Blue / red",
            "NIR / red edge",
            "Coastal / atmosphere / SWIR",
          ],
          ["绿光", "蓝光 / 红光", "近红外 / 红边", "海岸 / 大气 / 短波红外"],
        )
      : t(
          ["Coarse grid", "Smooth band", "Fine band", "Interpolation"],
          ["粗网格", "平滑波段", "精细波段", "插值细节"],
        );
  const toError = (code) => Object.assign(new Error("codec"), { code });
  const failureText = (code) =>
    [
      "",
      t(
        "Use an image up to 8 MiB decoded.",
        "请选择还原后不超过 8 MiB 的文件。",
      ),
      t(
        "Unsupported TIFF. Use a 13-channel uint16 strip image, a .swp archive or a .raw raster.",
        "不支持该 TIFF。请选择 13 通道 uint16 条带图像、.swp 压缩包或 .raw 栅格。",
      ),
      t(
        "Invalid SWP directory, damaged header or decoded file larger than 8 MiB.",
        "SWP 目录无效、文件头损坏，或还原结果超过 8 MiB。",
      ),
      t(
        "An encoded tile failed verification. No file was produced.",
        "编码块未通过校验，未生成新文件。",
      ),
      t(
        "The round trip changed bytes. Download disabled for this file.",
        "往返验证发现字节变化，已禁止下载此文件。",
      ),
      t("Cannot inspect this tile.", "无法查看这个图块。"),
      t(
        "Both dimensions must be between 1 and 4,096 pixels.",
        "两边尺寸应在 1 至 4,096 像素之间。",
      ),
      t(
        "RAW length must be width × height × 26 bytes.",
        "RAW 字节数应等于宽 × 高 × 26。",
      ),
      t(
        "This archive needs a different model. Use the CLI with the correct .swn file.",
        "此压缩包需要其他模型，请用命令行加载对应的 .swn 文件。",
      ),
      t(
        "The local worker did not start or stopped. Use a browser with WebAssembly SIMD support.",
        "本地处理未能启动或已停止。请使用支持 WebAssembly SIMD 的浏览器。",
      ),
      t("The window is outside the image.", "选区超出了图像范围。"),
      t("Open one file at a time.", "请每次打开一个文件。"),
      t("This file could not be read locally.", "无法在本地读取该文件。"),
    ][code];
  let failure = 0;
  function alertUser(code = 0) {
    failure = code;
    $("alert").hidden = !failure;
    txt("alert", failure ? failureText(failure) || failureText(10) : "");
  }

  const moduleBytes = bytes(bundle.module);
  const workerUrl = URL.createObjectURL(
    new Blob([$("worker").textContent], { type: "text/javascript" }),
  );
  function spawn() {
    const w = new Worker(workerUrl);
    const requests = new Map();
    let sequence = 0;
    let stopped = false;
    function close() {
      if (stopped) return;
      stopped = true;
      w.terminate();
      for (const p of requests.values()) p.reject(toError(10));
      requests.clear();
    }
    w.onmessage = ({ data }) => {
      const p = requests.get(data.id);
      if (!p) return;
      requests.delete(data.id);
      if (data.error) p.reject(toError(data.error));
      else p.resolve(data);
    };
    w.onerror = (e) => {
      e.preventDefault();
      close();
    };
    w.onmessageerror = close;
    function call(op, params = {}, transfer = []) {
      if (stopped) return Promise.reject(toError(10));
      return new Promise((resolve, reject) => {
        const id = ++sequence;
        requests.set(id, { resolve, reject });
        w.postMessage({ id, op, ...params }, transfer);
      });
    }
    return { call, close };
  }

  let current = null,
    job = null,
    generation = 0;
  let x = 0,
    y = 0,
    band = 3,
    view = "rgb";
  const pickers = [...document.querySelectorAll("[data-key]")];
  const modes = [...document.querySelectorAll("[data-view]")];

  const profileButtons = [...document.querySelectorAll("[data-profile]")];
  const activeModel = (run) => (run.profile === 2 ? "Grid" : "EuroSAT");
  function profileState() {
    const run = current;
    const ready = run && run.kind !== 3;
    $("profiles").hidden = !ready;
    $("profiles").setAttribute(
      "aria-label",
      t("Re-encode with a profile", "选择模型并重新编码"),
    );
    for (const b of profileButtons) {
      const id = Number(b.dataset.profile);
      b.disabled = !ready || !!job;
      b.setAttribute("aria-pressed", String(ready && id === run.requested));
    }
    if (!ready) return;
    txt(
      "selectedProfile",
      run.requested === 0 ? "→ " + activeModel(run) : t("Compare", "比大小"),
    );
    const size = (n) => (n ? fmt(n) + " B" : t("Try", "试算"));
    txt("gridSize", size(run.gridBytes));
    txt("euroSize", size(run.eurosatBytes));
  }
  function changeProfile(profile) {
    const run = current;
    if (!run || run.kind === 3 || job || run.requested === profile) return;
    const opts = { profile };
    if (run.kind === 2) Object.assign(opts, { w: run.width, h: run.height });
    return openData(run.name, run.key, () => run.plain.slice(), opts, true);
  }
  function selectedArea(run) {
    const side = Number($("windowSide").value);
    const w = Math.min(side, run.width),
      h = Math.min(side, run.height);
    const left = Math.max(0, Math.min(x - Math.floor(w / 2), run.width - w));
    const top = Math.max(0, Math.min(y - Math.floor(h / 2), run.height - h));
    const firstX = 64 * Math.floor(left / 64),
      firstY = 64 * Math.floor(top / 64);
    const right = Math.min(run.width, 64 * Math.ceil((left + w) / 64));
    const bottom = Math.min(run.height, 64 * Math.ceil((top + h) / 64));
    const tiles = run.tiles.filter(
      (v) =>
        v.col * 64 >= firstX &&
        v.col * 64 < right &&
        v.row * 64 >= firstY &&
        v.row * 64 < bottom,
    );
    return {
      rect: { x: left, y: top, w, h },
      touched: { x: firstX, y: firstY, w: right - firstX, h: bottom - firstY },
      tiles,
    };
  }
  function windowDisplay() {
    const run = current,
      active = !!run && $("area").open;
    $("gridOverlay").hidden = !active;
    $("saveCrop").disabled = !active || !!job || !!run?.cropping;
    if (!run) return;
    const { rect, touched, tiles } = selectedArea(run);
    const key = [rect.x, rect.y, rect.w, rect.h].join("-");
    if (run.windowKey !== key) {
      run.windowKey = key;
      run.saved = null;
      run.cropError = 0;
    }
    const result = run.saved;
    const status = run.cropping
      ? t("Decoding…", "正在解码…")
      : run.cropError
        ? failureText(run.cropError) || failureText(10)
        : result
          ? t("Verified ", "已核对 ") +
            fmt(result.length) +
            t(" bytes at ", " 字节，选区起点 ") +
            "(" +
            result.x +
            ", " +
            result.y +
            ")"
          : "";
    if ($("cropStatus").textContent !== status) txt("cropStatus", status);
    txt(
      "tileSummary",
      fmt(tiles.length) + " / " + fmt(run.tiles.length) + t(" tiles", " 块"),
    );
    if (!active) return;
    const showRect = (id, r) =>
      Object.assign($(id).style, {
        left: (r.x / run.width) * 100 + "%",
        top: (r.y / run.height) * 100 + "%",
        width: (r.w / run.width) * 100 + "%",
        height: (r.h / run.height) * 100 + "%",
      });
    showRect("cropFrame", rect);
    showRect("touched", touched);
    $("gridOverlay").style.backgroundSize =
      (64 / run.width) * 100 + "% " + (64 / run.height) * 100 + "%";
    const sum = (a) => a.reduce((n, tile) => n + tile.size, 0);
    const payload = sum(tiles),
      all = sum(run.tiles);
    txt(
      "cropInfo",
      "(" + rect.x + ", " + rect.y + ") · " + rect.w + " × " + rect.h,
    );
    txt(
      "cropCost",
      t("Tile payload ", "相交块载荷 ") +
        fmt(payload) +
        " / " +
        fmt(all) +
        " B · " +
        pct(payload / all) +
        t(
          " of coded tiles, excluding directory and envelope.",
          "，不含目录和原文件头尾。",
        ),
    );
  }
  async function saveArea() {
    const run = current;
    if (!run || job || run.cropping) return;
    const { rect } = selectedArea(run);
    const stamp = generation;
    const key = run.windowKey;
    run.saved = null;
    run.cropError = 0;
    run.cropping = true;
    windowDisplay();
    try {
      const { bytes } = await run.channel.call("crop", rect);
      if (current !== run || generation !== stamp) return;
      const { x: left, y: top, w, h } = rect;
      const length = w * h * 26;
      if (bytes.byteLength !== length) throw toError(5);
      download(bytes, "-x" + left + "-y" + top + "-" + w + "x" + h + ".raw");
      if (run.windowKey === key) run.saved = { length, x: left, y: top };
    } catch (e) {
      if (current === run && generation === stamp && run.windowKey === key)
        run.cropError = e.code || 10;
    } finally {
      run.cropping = false;
      if (current === run) windowDisplay();
    }
  }

  function busy(value) {
    profileState();
    windowDisplay();
    $("console").setAttribute("aria-busy", String(value));
    $("loading").hidden = !value;
    for (const id of ["savePlain", "savePacked"])
      $(id).disabled = value || !current;
  }
  function mark() {
    pickers.forEach((b) =>
      b.setAttribute(
        "aria-pressed",
        String(b.dataset.key === (job ? job.key : current?.key)),
      ),
    );
    modes.forEach((b) =>
      b.setAttribute("aria-pressed", String(b.dataset.view === view)),
    );
  }
  function stopPending() {
    if (job?.channel) job.channel.close();
    job = null;
    generation++;
  }
  function parse(run) {
    const count = Math.ceil(run.width / 64) * Math.ceil(run.height / 64);
    const buf = new DataView(
      run.packed.buffer,
      run.packed.byteOffset,
      run.packed.byteLength,
    );
    const base = 32 + count * 12 + run.prefix + run.suffix;
    let start = 0;
    const tiles = [];
    for (let i = 0; i < count; i++) {
      const end = buf.getUint32(28 + 12 * i, true);
      const tag = run.packed[base + start];
      const col = i % Math.ceil(run.width / 64),
        row = Math.floor(i / Math.ceil(run.width / 64));
      tiles.push({
        width: Math.min(64, run.width - col * 64),
        height: Math.min(64, run.height - row * 64),
        col,
        row,
        tag,
        stride: run.profile === 2 ? 18 : 12,
        size: end - start,
      });
      start = end;
    }
    return {
      ...run,
      tiles,
      raster: new DataView(
        run.plain.buffer,
        run.plain.byteOffset + run.prefix,
        run.width * run.height * 26,
      ),
      stretches: new Map(),
      pictures: new Map(),
      priming: false,
    };
  }

  async function openData(name, key, get, options = {}, reencode = false) {
    stopPending();
    const id = generation;
    job = { key };
    mark();
    alertUser();
    busy(true);
    txt("state", t("Reading ", "正在读取 ") + name);
    let channel;
    try {
      const data = await get();
      if (id !== generation) return;
      channel = spawn();
      job.channel = channel;
      await channel.call("init", { module: moduleBytes });
      const { run } = await channel.call("load", { bytes: data, options }, [
        data.buffer,
      ]);
      if (id !== generation) return;
      const next = {
        ...parse(run),
        channel,
        name,
        key,
        requested: run.compared ? (options.profile ?? 0) : run.profile,
      };
      const previous = current;
      if (reencode && previous?.compared) {
        next.eurosatBytes ||= previous.eurosatBytes;
        next.gridBytes ||= previous.gridBytes;
      }
      if (!run.compared) {
        if (run.profile === 2) next.gridBytes = run.packed.length;
        else next.eurosatBytes = run.packed.length;
      }
      current = next;
      job = null;
      if (previous) previous.channel.close();
      if (!reencode) {
        x = Math.floor(run.width / 2);
        y = Math.floor(run.height / 2);
      }
      mark();
      busy(false);
      render();
      txt("state", name + t(" verified", " 已通过校验"));
    } catch (e) {
      channel?.close();
      if (id !== generation) return;
      if (channel && current?.channel === channel) current = null;
      job = null;
      alertUser(e.code || 10);
      mark();
      busy(false);
      txt("state", t("Open failed", "打开失败"));
    }
  }
  function loadSample(key) {
    const sample = bundle.samples[key];
    return openData(sample.name, key, () => bytes(sample.content), {
      sample: true,
    });
  }
  function download(data, suffix) {
    const stem = current.name
      .replace(/\.[^.]+$/, "")
      .replace(/[^a-z0-9_-]/gi, "_")
      .slice(0, 75);
    const link = el("a");
    const url = URL.createObjectURL(
      new Blob([data], { type: "application/octet-stream" }),
    );
    link.href = url;
    link.download = "swathpack-" + (stem || "image") + suffix;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
  }
  function plainExtension() {
    return ["", ".tif", ".raw", ".bin"][current.kind];
  }
  function save(packed) {
    if (!current || job) return;
    if (packed) download(current.packed, ".swp");
    else download(current.plain, plainExtension());
  }

  let raw = null;
  function validateRaw() {
    if (!raw) return;
    const w = $("rawWidth").valueAsNumber;
    const h = $("rawHeight").valueAsNumber;
    const required = w * h * 26;
    const enough =
      Number.isInteger(w) &&
      Number.isInteger(h) &&
      w > 0 &&
      h > 0 &&
      w <= 4096 &&
      h <= 4096 &&
      required === raw.size;
    $("rawOpen").disabled = !enough;
    txt(
      "rawCount",
      fmt(raw.size) +
        t(" bytes. Expected ", " 字节。应为 ") +
        (Number.isFinite(required) ? fmt(required) : "—") +
        t(" bytes at these dimensions.", " 字节。"),
    );
  }
  function readFile(file, options = {}) {
    return openData(
      file.name,
      null,
      async () => {
        try {
          return new Uint8Array(await file.arrayBuffer());
        } catch {
          throw toError(13);
        }
      },
      options,
    );
  }
  function chooseFile(files) {
    if (!files.length) return;
    stopPending();
    mark();
    busy(false);
    if (comparisonOpen()) location.hash = "#lab";
    if (files.length !== 1) return alertUser(12);
    const file = files[0];
    const interleaved = /\.(bin|raw)$/i.test(file.name);
    if (!file.size || file.size > (8 << 20) + (interleaved ? 0 : 128 << 10))
      return alertUser(1);
    if (interleaved) {
      if (file.size % 26 !== 0) return alertUser(8);
      raw = file;
      const side = Math.sqrt(file.size / 26);
      if (Number.isInteger(side))
        $("rawWidth").value = $("rawHeight").value = String(side);
      validateRaw();
      $("rawDialog").showModal();
    } else readFile(file);
  }

  const at = (pos, b) => current.raster.getUint16((pos * 13 + b) * 2, true);
  const tileAt = (xx, yy) =>
    current.tiles[
      Math.floor(yy / 64) * Math.ceil(current.width / 64) + Math.floor(xx / 64)
    ];
  const offset = (tile, xx, yy, b) =>
    tile.stride * (((yy % 64) * tile.width + (xx % 64)) * 13 + b);
  function information(tile, p) {
    const mass = tile.map.getUint16(p + 6, true);
    return mass === 0 ? null : 15 - Math.log2(mass) + tile.map.getUint8(p + 8);
  }
  function traceTile(run, tile) {
    if (tile.map) return Promise.resolve();
    if (!tile.promise)
      tile.promise = run.channel
        .call("trace", { col: tile.col, row: tile.row })
        .then(({ codes }) => {
          if (codes.byteLength !== tile.width * tile.height * 13 * tile.stride)
            throw toError(6);
          tile.map = new DataView(
            codes.buffer,
            codes.byteOffset,
            codes.byteLength,
          );
        });
    return tile.promise;
  }

  function limits(b) {
    if (!current.stretches.has(b)) {
      const n = current.width * current.height;
      const table = new Uint32Array(65536);
      for (let i = 0; i < n; i++) table[at(i, b)]++;
      function quantile(p) {
        let limit = Math.floor((n - 1) * p);
        for (let i = 0; i < table.length; i++)
          if ((limit -= table[i]) < 0) return i;
        return 65535;
      }
      let lo = quantile(0.01),
        hi = quantile(0.99);
      if (hi === lo) {
        lo = quantile(0);
        hi = quantile(1);
      }
      current.stretches.set(b, [lo, hi]);
    }
    return current.stretches.get(b);
  }
  const ramp = [
    [23, 34, 48],
    [46, 88, 124],
    [39, 151, 145],
    [165, 212, 142],
    [253, 220, 114],
    [238, 109, 75],
  ];
  const costColors = Array.from({ length: 256 }, (_, k) => {
    const t = ((ramp.length - 1) * k) / 255,
      lo = Math.floor(t),
      hi = Math.min(lo + 1, ramp.length - 1);
    return ramp[lo].map((v, i) => v + (ramp[hi][i] - v) * (t - lo));
  });
  function draw() {
    if (!current) return;
    const run = current;
    const w = run.width,
      h = run.height;
    const canvas = $("image");
    if (canvas.width !== w) canvas.width = w;
    if (canvas.height !== h) canvas.height = h;
    const ctx = canvas.getContext("2d", { alpha: false });
    const composite = view === "rgb" || view === "nir";
    const channel =
      view === "rgb" ? [3, 2, 1] : view === "nir" ? [7, 3, 2] : [band];
    const cost = view === "cost";
    const k = composite ? view : view + band;
    const legend = $("colors");
    txt(
      "colors",
      cost
        ? codes[band] + t(" · 0–12+ bits", " · 0–12+ 位")
        : channel.map((i) => codes[i]).join(" / "),
    );
    txt(
      "stretch",
      cost
        ? t("Gray = repeated", "灰色为重复行列")
        : t("1–99% stretch", "1–99% 拉伸"),
    );
    legend.style.setProperty(
      "--ramp",
      cost
        ? "linear-gradient(to right," +
            ramp.map((a) => "rgb(" + a.join(",") + ")").join(",") +
            ")"
        : composite
          ? ""
          : "linear-gradient(90deg,#252525,#fff)",
    );
    if (cost && run.tiles.some((tile) => !tile.map)) {
      if (!run.priming) fillTrace(run);
      return;
    }
    let picture = run.pictures.get(k);
    if (!picture) {
      picture = ctx.createImageData(w, h);
      const out = picture.data;
      if (cost) {
        for (const tile of run.tiles) {
          for (let j = 0; j < tile.height; j++)
            for (let i = 0; i < tile.width; i++) {
              const pos = (tile.row * 64 + j) * w + tile.col * 64 + i;
              const q = information(tile, offset(tile, i, j, band));
              const colors =
                q === null
                  ? [96, 99, 102]
                  : costColors[Math.min(255, Math.round((q * 255) / 12))];
              out.set(colors, 4 * pos);
              out[4 * pos + 3] = 255;
            }
        }
      } else {
        for (let c = 0; c < 3; c++) {
          const b = channel[c] ?? band;
          const [lo, hi] = limits(b);
          const scale = 1 / Math.max(1, hi - lo);
          for (let p = 0; p < w * h; p++) {
            const z = Math.max(0, (at(p, b) - lo) * scale);
            out[4 * p + c] = hi === lo ? 125 : 8 + 247 * Math.pow(z, 0.79);
            out[4 * p + 3] = 255;
          }
        }
      }
      if (run.pictures.size >= 5)
        run.pictures.delete(run.pictures.keys().next().value);
      run.pictures.set(k, picture);
    }
    ctx.putImageData(picture, 0, 0);
    if (!job) $("loading").hidden = true;
  }

  async function fillTrace(run) {
    run.priming = true;
    $("loading").hidden = false;
    try {
      for (const tile of run.tiles) {
        if (run !== current || view !== "cost") break;
        await traceTile(run, tile);
      }
      if (current === run && view === "cost") draw();
    } catch (e) {
      if (current === run) {
        alertUser(e.code || 6);
        view = "rgb";
        mark();
        draw();
      }
    } finally {
      run.priming = false;
      if (run === current && !job) $("loading").hidden = true;
    }
  }

  function axes(node, n, size, vertical) {
    node.replaceChildren();
    if (size < 25) return;
    const values = new Set([0]);
    for (const fraction of [0.25, 0.5, 0.75]) {
      if (size > 190) values.add(Math.floor(fraction * n));
    }
    if (size > 58) values.add(n - 1);
    for (const v of values) {
      const a = el("span", v);
      a.style[vertical ? "top" : "left"] = ((v + 0.5) * size) / n + "px";
      node.append(a);
    }
  }
  function resize() {
    if (!current || $("labPage").hidden) return;
    const p = $("plane"),
      w = current.width,
      h = current.height;
    const small = p.clientWidth < 440,
      dx = small ? 32 : 41,
      dy = small ? 24 : 30;
    const scale = Math.min(
      (p.clientWidth - 2 * dx + 14) / w,
      (p.clientHeight - dy - 14) / h,
    );
    if (scale <= 0) return;
    const width = Math.max(2, Math.round(w * scale)),
      height = Math.max(2, Math.round(h * scale));
    const left = Math.round((p.clientWidth - width + 15) / 2);
    const top = Math.round((p.clientHeight - height + dy - 14) / 2);
    function place(id, u, v) {
      Object.assign($(id).style, { left: u + "px", top: v + "px" });
    }
    place("imageFrame", left, top);
    Object.assign($("imageFrame").style, {
      width: width + "px",
      height: height + "px",
    });
    place("xAxis", left, top - 6);
    place("yAxis", left - 8, top);
    axes($("xAxis"), w, width, false);
    axes($("yAxis"), h, height, true);
    $("reticle").style.setProperty(
      "--sz",
      Math.min(19, Math.max(11, Math.floor(scale) + 5)) + "px",
    );
  }
  function move(xx, yy) {
    if (!current) return;
    x = Math.min(Math.max(0, xx), current.width - 1);
    y = Math.min(Math.max(0, yy), current.height - 1);
    probe();
  }
  function position(e) {
    if (!current) return;
    const rect = $("imageFrame").getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    move(
      Math.floor(((e.clientX - rect.left) / rect.width) * current.width),
      Math.floor(((e.clientY - rect.top) / rect.height) * current.height),
    );
  }

  const bars = codes.map((name, i) => {
    const b = el("button");
    b.append(el("i"), el("span", name.slice(1)));
    b.onclick = () => selectBand(i);
    $("spectrum").append(b);
    return b;
  });
  function selectBand(next) {
    band = next;
    $("band").value = String(band);
    if (!current) return;
    if (view === "cost" || view === "mono") draw();
    probe();
  }
  function field(label, value) {
    const row = el("div");
    row.append(el("dt", label), el("dd", value));
    $("layoutInfo").append(row);
  }
  function layout(tile, code) {
    const r = current;
    $("layoutInfo").replaceChildren();
    field(t("Original bytes", "原始字节"), fmt(r.plain.length));
    field(t("Packed bytes", "压缩字节"), fmt(r.packed.length));
    field(
      t("Preserved prefix / suffix", "保留的头部 / 尾部"),
      fmt(r.prefix) + " / " + fmt(r.suffix),
    );
    field(t("Original CRC-32", "还原文件 CRC-32"), hex(r.crc));
    field(t("Active profile", "当前模型"), activeModel(r));
    if (r.key && bundle.samples[r.key]?.source)
      field(
        t("Validation source", "验证集来源"),
        bundle.samples[r.key].source.split("__")[0],
      );
    field(t("Model CRC-32", "模型 CRC-32"), hex(r.model));
    field(t("Tile column / row", "图块列 / 行"), tile.col + " / " + tile.row);
    field(t("Tile payload", "图块载荷"), fmt(tile.size) + " B");
    field(
      t("Tile mode", "图块模式"),
      tile.tag ? t("Learned", "学习编码") : t("Literal", "原样存储"),
    );
    field(t("Stored bands", "存储波段"), "13 × uint16");
    if (code) {
      field(t("Event number in tile", "块内事件序号"), fmt(1 + code.rank));
      field(t("Symbol frequency", "符号频数"), code.mass + " / 32768");
      field(t("Literal bits", "附加位数"), code.k);
      if (code.candidates) {
        field(t("Shared right shift", "共同右移位数"), code.shift);
        field(
          t("Corrected edge", "光谱校正边缘"),
          fmt(code.candidates[0]) + " DN",
        );
        field(t("Original edge", "原始边缘"), fmt(code.candidates[1]) + " DN");
        field(t("Local plane", "局部平面"), fmt(code.candidates[2]) + " DN");
      }
    }
    txt(
      "theory",
      t(
        "Estimated bits = 15 − log₂(frequency) + literal bits. This is the information assigned to the observed value, excluding shared overhead, byte rounding and coder state. Duplicate lines have no event. For literal tiles the estimates describe the model that was bypassed.",
        "估计位数 = 15 − log₂(符号频数) + 附加位数。该值描述模型给实际读数分配的信息量，不含文件头、掩码、编码状态及字节取整。重复行列没有单独的编码事件。若图块原样存储，估计值仅展示未采用的模型预测。",
      ),
    );
  }
  function probe() {
    if (!current) return;
    const run = current;
    $("reticle").style.setProperty("--x", (100 * (x + 0.5)) / run.width + "%");
    $("reticle").style.setProperty("--y", (100 * (y + 0.5)) / run.height + "%");
    windowDisplay();
    txt("coord", "X " + x + "  /  Y " + y);
    const values = codes.map((_, b) => at(y * run.width + x, b));
    const max = Math.max(1, ...values);
    const names = bandNames();
    bars.forEach((node, i) => {
      node.firstChild.style.setProperty(
        "--height",
        Math.max(2, (74 * values[i]) / max) + "%",
      );
      node.title = codes[i] + " · " + names[i] + " · " + values[i] + " DN";
      node.setAttribute("aria-label", node.title);
      node.setAttribute("aria-pressed", String(i === band));
    });
    const value = values[band];
    const tile = tileAt(x, y);
    txt("value", fmt(value));
    $("imageFrame").setAttribute(
      "aria-label",
      t("Sample grid, ", "样本格网，") +
        $("coord").textContent +
        ", " +
        codes[band] +
        ", " +
        value +
        " DN",
    );
    if (!tile.map) {
      txt("prediction", "…");
      txt("surprise", "…");
      txt("network", "");
      txt("explain", "");
      layout(tile, null);
      if (!tile.awaiting) {
        tile.awaiting = true;
        traceTile(run, tile)
          .then(() => {
            if (run === current && tileAt(x, y) === tile) probe();
          })
          .catch((e) => {
            if (run === current) alertUser(e.code || 6);
          });
      }
      return;
    }
    const off = offset(tile, x, y, band);
    const cost = information(tile, off);
    if (cost === null) {
      txt("prediction", "—");
      txt("surprise", "—");
      txt("network", t("Exact repeat", "完全重复"));
      txt(
        "explain",
        t(
          "Restored from a neighboring line. No symbol is coded here.",
          "从相邻的行或列恢复，此处没有独立编码符号。",
        ),
      );
      layout(tile, null);
      return;
    }
    const map = tile.map;
    const shift = map.getUint8(off + 9);
    const step = 2 ** shift;
    const mean = (map.getUint32(off, true) / 8) * step;
    const candidates =
      run.profile === 2
        ? [12, 14, 16].map((n) => map.getUint16(off + n, true) * step)
        : null;
    const group = map.getUint8(off + 5);
    const rank = map.getUint16(off + 10, true);
    const k = map.getUint8(off + 8);
    txt(
      "prediction",
      fmt(mean, mean % 1 === 0 ? 0 : 3).replace(/(\.\d*[1-9])0+$/, "$1"),
    );
    txt("surprise", fmt(cost, 2));
    txt("network", networks()[group] + t(" model", "模型"));
    const delta = value - mean;
    const error = (delta > 0 ? "+" : "") + String(delta);
    txt(
      "explain",
      !tile.tag
        ? t(
            "Literal tile. These predictions were bypassed.",
            "此图块按原样存储，预测仅供参考。",
          )
        : t(
            "Residual " +
              error +
              " DN · Event " +
              fmt(rank + 1) +
              " in decoding order",
            "残差 " + error + " DN · 块内解码顺序第 " + fmt(rank + 1) + " 位",
          ),
    );
    layout(tile, {
      rank,
      k,
      mass: map.getUint16(off + 6, true),
      shift,
      candidates,
    });
  }

  function render() {
    mark();
    profileState();
    if (!current) return;
    const run = current;
    const source = run.plain.length,
      packed = run.packed.length;
    txt("sourceName", run.name);
    $("sourceName").title = run.name;
    txt("dimensions", run.width + " × " + run.height + " × 13");
    txt("ratio", fmt(source / packed, 2) + "×");
    txt("bits", fmt((8 * packed) / (run.width * run.height * 13), 2));
    txt("beforeSize", t("Original ", "原文件 ") + fmt(source) + " B");
    txt("afterSize", t("Packed ", "压缩后 ") + fmt(packed) + " B");
    $("fill").style.width = Math.min(100, (100 * packed) / source) + "%";
    txt(
      "recovery",
      run.compared
        ? t("Byte-identical", "逐字节一致")
        : t("Checksums passed", "校验和通过"),
    );
    txt("restored", t("Restore ", "还原 ") + plainExtension());
    resize();
    draw();
    probe();
  }
  const lead = "full-37",
    primary = "lift-jxl",
    standard = "jpegxl-vertical-9";
  const data = bundle.evidence;

  const cross = bundle.transfer;
  const transferOpen = () => location.hash === "#transfer";
  const gridOpen = () => location.hash === "#grid";
  const comparisonOpen = () =>
    transferOpen() || gridOpen() || location.hash === "#evidence";
  const gridReport = makeGridReport({
    $,
    el,
    txt,
    fmt,
    t,
    pct,
    summaryStat,
    note,
    source: bundle.grid,
    rates,
  });
  const factor = (n) => fmt(n, 2) + "×";
  function crossRows() {
    const list = new Map();
    const add = (key, name, row) =>
      list.set(key, { name, bytes: row.bytes, count: row.patches * 36 });
    add("all", t("All 50 locations", "全部 50 个地点"), cross.overall);
    const zones = {
      AF: ["Africa", "非洲"],
      AS: ["Asia", "亚洲"],
      NA: ["North America", "北美洲"],
      OC: ["Oceania", "大洋洲"],
      SA: ["South America", "南美洲"],
    };
    for (const [key, row] of Object.entries(cross.zone))
      add("zone:" + key, t(...zones[key]), row);
    for (const [key, row] of Object.entries(cross.clear_bin)) {
      const low = Number(key) * 20,
        high = low === 80 ? 100 : low + 19;
      add("clear:" + key, t("Clear ", "晴空 ") + low + "–" + high + "%", row);
    }
    cross.patch_bytes.forEach((bytes, i) =>
      add("patch:" + i, bundle.locations[i], { bytes, patches: 1 }),
    );
    return list;
  }
  function transferNotes() {
    const ratio = cross.overall.bytes[lead] / cross.overall.bytes[standard];
    const jxl = cross.comparisons[standard];
    const larger = jxl.patches_smaller_equal_larger[2];
    txt(
      "evidenceIntro",
      t(
        "The original EuroSAT model loses to JPEG XL at all 50 locations here. This separate follow-up uses Sentinel-2 L1C data from five regions outside Europe. Six codecs recovered all 1,800 derived TIFFs exactly.",
        "原版 EuroSAT 模型在这 50 个地点全部落后于 JPEG XL。这项独立的后续实验使用欧洲以外五个地区的 Sentinel-2 L1C 数据。六种方案都逐字节还原了 1,800 份切片 TIFF。",
      ),
    );
    $("headline").replaceChildren();
    summaryStat(
      t("Size relative to JPEG XL", "相对 JPEG XL 的文件大小"),
      factor(ratio),
      t("Higher values cost more bytes", "数值越大，占用空间越多"),
    );
    summaryStat(
      t("Locations with larger files", "文件更大的地点数"),
      larger + " / " + cross.overall.patches,
      t("36 chips per location", "每个地点汇总 36 块"),
    );
    summaryStat(
      t("SwathPack file rate", "SwathPack 完整文件码率"),
      fmt(cross.bits_per_sample[lead], 3),
      t("Bits per band sample", "位 / 波段样本"),
    );
    $("benchmarkNotes").replaceChildren();
    note(
      t("What changed?", "输入有何不同"),
      t(
        "Across all 13 bands together, the codec can remove no complete repeated lines here. Looking at 20 m and 60 m bands separately reveals " +
          pct(bundle.diagnostic["20m"].removable_site_fraction) +
          " and " +
          pct(bundle.diagnostic["60m"].removable_site_fraction) +
          " redundant positions. All values also divide exactly by four. These observations describe the inputs. They do not isolate the cause of the size gap.",
        "这里没有可在全部 13 个波段同时去重的行列。分别检查 20 米和 60 米波段时，可去重的位置却达到 " +
          pct(bundle.diagnostic["20m"].removable_site_fraction) +
          " 和 " +
          pct(bundle.diagnostic["60m"].removable_site_fraction) +
          "。所有读数也都能被 4 整除。这些差异能描述输入，还不能单独解释每个因素的影响。",
      ),
    );
    note(
      t("What was counted?", "计量范围"),
      t(
        "Take 36 non-overlapping chips from the middle of each of 50 patches, move B8A to the last channel and wrap each chip in a 196-byte TIFF header. Rates count the full compressed versions of those files. Source geotags, margins and containers are outside this comparison. Shared parameters are already available to the decoder.",
        "从每张影像中心取 36 个互不重叠的小块，将 B8A 移到末尾，每块加上 196 字节 TIFF 文件头。统计这些文件压缩后的全部字节。源数据的地理标签、边缘和容器未参与评测。假设解码器已有共享参数。",
      ),
    );
    note(
      t("How to read the panel", "如何理解这组样本"),
      t(
        "Each zone contributes two sites to each of five bins of clear-sky percentage. The percentage comes from original patch metadata, not individual chips. Parameters stayed fixed after EuroSAT. The patches are a stratified case study, with no global prevalence weighting.",
        "每个地区按整张影像的晴空比例分成五档，每档选两个地点。这里沿用 EuroSAT 的参数。晴空比例取自原始影像的元数据，分层样本没有按全球实际分布加权。",
      ),
    );
  }
  function label(key) {
    if (gridOpen()) return gridReport.label(key);
    return (
      {
        "full-37": "SwathPack",
        "full-83": t("Refit · seed 83", "重新训练 · 种子 83"),
        "full-149": t("Refit · seed 149", "重新训练 · 种子 149"),
        "uncalibrated-37": t("Uncalibrated", "未校准频率表"),
        "location-37": t("Location head only", "只保留位置输出"),
        "scale-37": t("Scale head only", "只保留尺度输出"),
        "filters-37": t(
          "Fitted filters · no network",
          "学习滤波器 · 无神经网络",
        ),
        "linear-37": t(
          "Linear filters · no network",
          "线性滤波器 · 无神经网络",
        ),
        "jpegxl-vertical-9": "JPEG XL",
        "jpeg2k-native-5": "JPEG 2000",
        "jpegls-vertical": "JPEG-LS",
        "lerc-vertical": "LERC",
        "zstd-19": "Zstandard",
        "bitshuffle-19": "Bitshuffle + Zstd",
        "delta-19": t("Delta + Zstd", "差分 + Zstd"),
        "ccsds-default": t("CCSDS 123 · default", "CCSDS 123 · 默认"),
        "ccsds-hybrid-3-early": t("CCSDS 123 · tuned", "CCSDS 123 · 调优"),
        "trim-jxl": t("Line masks + JPEG XL", "去重行列 + JPEG XL"),
        "lift-jxl": t("Lifting + JPEG XL", "插值滤波 + JPEG XL"),
      }[key] || key
    );
  }
  function summaryStat(name, value, note) {
    const node = el("div");
    node.append(el("b", name), el("strong", value), el("span", note));
    $("headline").append(node);
  }
  function note(title, body) {
    $("benchmarkNotes").append(el("h2", title), el("p", body));
  }

  function rates() {
    const key = $("subset").value;
    const grid = gridOpen();
    if (grid) gridReport.sync();
    const row = grid
      ? gridReport.row(key)
      : transferOpen()
        ? crossRows().get(key)
        : key === "all"
          ? {
              count: data.files,
              bytes: Object.fromEntries(
                Object.entries(data.methods).map(([name, m]) => [
                  name,
                  m.bytes,
                ]),
              ),
            }
          : key.startsWith("cat:")
            ? data.categories[key.slice(4)]
            : data.cells[key.slice(4)];
    const total = row.bytes;
    const unit = $("unit").value;
    const max = Math.max(...Object.values(total));
    const diff = grid ? 0 : 1 - total[lead] / total[primary];
    $("rates").replaceChildren();
    if (grid) gridReport.table(row);
    else if (transferOpen()) {
      const size = factor(total[lead] / total[standard]);
      txt(
        "tableIntro",
        t(
          fmt(row.count) +
            " files. SwathPack takes " +
            size +
            " the space of JPEG XL. Shorter bars mean fewer bytes.",
          "共 " +
            fmt(row.count) +
            " 个文件。SwathPack 占用空间为 JPEG XL 的 " +
            size +
            "。条形越短，文件越小。",
        ),
      );
    } else
      txt(
        "tableIntro",
        t(
          fmt(row.count) +
            (row.count === 1
              ? " file. SwathPack saves "
              : " files. SwathPack saves ") +
            pct(diff) +
            " against lifting + JPEG XL here. Shorter bars mean fewer bytes.",
          "该范围有 " +
            fmt(row.count) +
            " 个文件。相对插值滤波 + JPEG XL，SwathPack 节省 " +
            pct(diff) +
            "。条形越短，文件越小。",
        ),
      );
    for (const [name, n] of Object.entries(total).sort((a, b) => a[1] - b[1])) {
      const li = el("li"),
        bar = el("i");
      li.className =
        name === (grid ? gridReport.lead : lead)
          ? "chosen"
          : name ===
              (grid ? gridReport.primary : transferOpen() ? standard : primary)
            ? "reference"
            : "";
      bar.style.width = (n * 100) / max + "%";
      bar.setAttribute("aria-hidden", "true");
      li.dataset.method = name;
      li.title = name + " · " + fmt(n) + " B";
      li.append(
        el("span", label(name)),
        bar,
        el(
          "b",
          unit === "bits"
            ? fmt((8 * n) / (data.samples_per_file * row.count), 3)
            : fmt(n),
        ),
      );
      $("rates").append(li);
    }
  }
  function options() {
    const pick = $("subset"),
      previous = pick.value;
    if (gridOpen()) return gridReport.options(previous);
    if (transferOpen()) {
      const rows = crossRows();
      pick.replaceChildren(
        ...Array.from(rows, ([key, row]) => new Option(row.name, key)),
      );
      pick.value = rows.has(previous) ? previous : "all";
      return;
    }
    pick.replaceChildren(new Option(t("All test files", "全部测试图"), "all"));
    const categories = {
      AnnualCrop: "一年生作物",
      Forest: "森林",
      HerbaceousVegetation: "草本植被",
      Highway: "公路",
      Industrial: "工业用地",
      Pasture: "牧场",
      PermanentCrop: "多年生作物",
      Residential: "住宅区",
      River: "河流",
      SeaLake: "海洋与湖泊",
    };
    for (const [name, record, tag] of [
      [t("Land cover", "地表类型"), data.categories, "cat:"],
      [t("Geographic cell", "地理网格"), data.cells, "geo:"],
    ]) {
      const group = el("optgroup");
      group.label = name;
      for (const key of Object.keys(record)) {
        const name =
          tag === "cat:"
            ? t(key.replace(/([a-z])([A-Z])/g, "$1 $2"), categories[key])
            : t("Cell ", "网格 ") + key;
        group.append(new Option(name, tag + key));
      }
      pick.append(group);
    }
    pick.value = Array.from(pick.options).some((opt) => opt.value === previous)
      ? previous
      : "all";
  }
  function evidence() {
    const followup = transferOpen();
    const grid = gridOpen();
    $("explorer").hidden = !grid;
    $("evidencePage").classList.toggle("transfer", followup);
    $("evidenceLink").href =
      grid || !comparisonOpen()
        ? "#grid"
        : followup
          ? "#transfer"
          : "#evidence";
    for (const [id, active] of [
      ["euroTab", !grid && !followup],
      ["gridTab", grid],
      ["cloudTab", followup],
    ]) {
      if (active) $(id).setAttribute("aria-current", "page");
      else $(id).removeAttribute("aria-current");
    }
    txt(
      "scopeLabel",
      followup
        ? t("External panel", "跨来源分层测试")
        : t("Geographic holdout", "地理隔离测试集"),
    );
    const root =
      "https://github.com/EeeEricxiao/swathpack/blob/main/" +
      (grid ? "grid/" : "") +
      "study/";
    $("protocol").href =
      root + (followup ? "transfer-plan.md" : "measurement.md");
    $("recordsLink").href =
      root + (followup ? "records/transfer.csv" : "records/test.csv");
    options();
    if (grid) gridReport.render();
    rates();
    if (grid) return;
    if (followup) return transferNotes();
    const matched = data.methods[primary];
    const count = fmt(data.files),
      regions = data.regions;
    txt(
      "evidenceIntro",
      t(
        "All " +
          count +
          " test files come from " +
          regions +
          " geographic cells excluded from training and validation. Each of the 19 encoders had to recover every byte of the TIFF, including its geotags. On a second source, CloudSEN12, the same model loses to JPEG XL at all 50 locations.",
        "测试集包含 " +
          regions +
          " 个未参与训练和验证的地理网格，共 " +
          count +
          " 张图。19 种方案都必须逐字节还原整份 TIFF，包括地理标签。换到 CloudSEN12 后，同一个模型在全部 50 个地点都落后于 JPEG XL。",
      ),
    );
    $("headline").replaceChildren();
    const interval = matched.cell_percentiles_95.map(pct).join(" – ");
    summaryStat(
      t("Saving vs. lifting + JPEG XL", "比插值滤波 + JPEG XL 节省"),
      pct(matched.saving),
      t("95% cell interval ", "95% 地区重采样区间 ") + interval,
    );
    summaryStat(
      t("Saving vs. JPEG XL", "比常规 JPEG XL 节省"),
      pct(data.methods[standard].saving),
      t("Validation-selected lossless profile", "使用验证集选定的无损配置"),
    );
    summaryStat(
      t("SwathPack file rate", "SwathPack 完整文件码率"),
      fmt(data.methods[lead].bits_per_sample, 3),
      t("Bits per band sample", "位 / 波段样本"),
    );
    $("benchmarkNotes").replaceChildren();
    note(
      t("What was held constant?", "比较条件"),
      t(
        "The primary comparator uses the same exact line masks, scan directions and fitted interpolation filters. It compresses four stacks with JPEG XL. Removing the neural network while keeping SwathPack’s entropy coder gives a separate contrast of " +
          pct(data.methods["filters-37"].saving) +
          " in favor of the full model.",
        "主对照采用完全相同的重复行列掩码、扫描方向与学习滤波器，再将四组数据交给 JPEG XL 压缩。另一个对照保留 SwathPack 熵编码器，仅关闭神经网络，完整模型相对它节省 " +
          pct(data.methods["filters-37"].saving) +
          "。",
      ),
    );
    note(
      t("Who pays for the model?", "模型也占空间"),
      t(
        "The bars assume a shared decoder. Charging the 84,332-byte model and the comparator’s 1,280-byte filter bank once per collection gives " +
          pct(data.saving_charged_once_vs_lift_jxl) +
          " savings. At these mean sizes, sending the model pays off against the primary comparator after " +
          data.break_even_at_mean_sizes_vs_lift_jxl +
          " files. One file sent with its own model averages " +
          fmt(data.mean_single_file_with_model) +
          " bytes.",
        "图中假设接收端已有解码参数。整批分别计入 84,332 字节模型和对照方案的 1,280 字节滤波器后，仍节省 " +
          pct(data.saving_charged_once_vs_lift_jxl) +
          "。按平均大小估算，需传输 " +
          data.break_even_at_mean_sizes_vs_lift_jxl +
          " 张图才能抵消额外的模型成本。若每个文件单独附带模型，平均占用 " +
          fmt(data.mean_single_file_with_model) +
          " 字节。",
      ),
    );
    const tm = bundle.timing;
    note(
      t("One CPU worker", "单线程实测"),
      t(
        "Across three passes of 256 fixed test images, median encode and decode times were " +
          fmt(tm.encode.median_ms, 2) +
          " ms and " +
          fmt(tm.decode.median_ms, 2) +
          " ms on a Core Ultra 9 275HX. The native program used loaded weights and in-memory input. This browser is not being timed.",
        "在 Core Ultra 9 275HX 上，将固定的 256 张测试图运行 3 遍，编码中位数为 " +
          fmt(tm.encode.median_ms, 2) +
          " 毫秒，解码为 " +
          fmt(tm.decode.median_ms, 2) +
          " 毫秒。测试使用已载入权重和内存输入的原生程序，未计量本页面速度。",
      ),
    );
    note(
      t("Scope", "适用范围"),
      t(
        "The interval resamples 26 geographic cells with replacement 20,000 times. Cell sizes vary from one image to 1,265. These files are 64 × 64 chips resampled onto a common grid. The rates may change for other sensors or resampling pipelines.",
        "区间由 26 个地理网格有放回重采样 20,000 次计算得到。每个网格有 1 到 1,265 张图。测试对象为重采样到共同网格的 64 × 64 小图，换用其他传感器或重采样流程时，结果可能变化。",
      ),
    );
  }

  function navigate() {
    const show = comparisonOpen();
    $("labPage").hidden = show;
    $("evidencePage").hidden = !show;
    for (const [id, on] of [
      ["labLink", !show],
      ["evidenceLink", show],
    ]) {
      if (on) $(id).setAttribute("aria-current", "page");
      else $(id).removeAttribute("aria-current");
    }
    if (show) evidence();
    else {
      $("evidenceLink").href = "#grid";
      if (!current && !job && !failure) loadSample("ridges");
      else render();
    }
    window.scrollTo(0, 0);
  }
  function translate() {
    document.documentElement.lang = t("en", "zh-Hans");
    document.title =
      "SwathPack · " + t("Multispectral compression", "多光谱无损压缩");
    txt("language", t("中文", "EN"));
    $("language").lang = t("zh-Hans", "en");
    $("language").setAttribute(
      "aria-label",
      t("切换到中文", "Switch to English"),
    );
    for (const n of document.querySelectorAll("[data-zh]")) {
      if (n.dataset.en === undefined) n.dataset.en = n.textContent;
      n.textContent = t(n.dataset.en, n.dataset.zh);
    }
    const names = bandNames();
    $("band").replaceChildren(
      ...codes.map((code, i) => new Option(code + " · " + names[i], String(i))),
    );
    $("band").value = String(band);
    $("spectrum").setAttribute(
      "aria-label",
      t("Pixel values by band", "各波段像素读数"),
    );
    alertUser(failure);
    validateRaw();
    evidence();
    render();
  }

  $("language").onclick = () => {
    chinese = !chinese;
    // File URLs may disallow history changes. The toggle itself is local.
    try {
      const url = new URL(location.href);
      url.searchParams.set("lang", chinese ? "zh" : "en");
      history.replaceState(null, "", url);
    } catch {}
    translate();
  };
  $("openFile").onclick = () => $("picker").click();
  $("picker").onchange = () => {
    chooseFile($("picker").files);
    $("picker").value = "";
  };
  profileButtons.forEach(
    (b) => (b.onclick = () => changeProfile(Number(b.dataset.profile))),
  );
  $("windowSide").onchange = windowDisplay;
  $("area").ontoggle = () => {
    windowDisplay();
    resize();
  };
  $("saveCrop").onclick = saveArea;
  $("savePacked").onclick = () => save(true);
  $("savePlain").onclick = () => save(false);
  $("rawWidth").oninput = validateRaw;
  $("rawHeight").oninput = validateRaw;
  $("rawCancel").onclick = () => $("rawDialog").close();
  $("rawOpen").onclick = () => {
    const file = raw;
    $("rawDialog").close();
    if (file)
      readFile(file, {
        w: $("rawWidth").valueAsNumber,
        h: $("rawHeight").valueAsNumber,
      });
  };
  $("rawDialog").onclose = () => {
    raw = null;
  };
  for (const n of pickers) n.onclick = () => loadSample(n.dataset.key);
  for (const n of modes)
    n.onclick = () => {
      view = n.dataset.view;
      mark();
      draw();
    };
  $("band").onchange = () => selectBand(Number($("band").value));
  $("subset").onchange = rates;
  $("unit").onchange = rates;
  window.addEventListener("hashchange", navigate);
  window.addEventListener("resize", resize);
  if ("ResizeObserver" in window)
    new ResizeObserver(resize).observe($("plane"));
  const frame = $("imageFrame");
  frame.onpointerdown = (e) => {
    if (!e.isPrimary || e.button !== 0) return;
    frame.focus({ preventScroll: true });
    frame.setPointerCapture(e.pointerId);
    position(e);
  };
  frame.onpointermove = (e) => {
    if (frame.hasPointerCapture(e.pointerId)) position(e);
  };
  frame.onkeydown = (e) => {
    const delta = {
      ArrowDown: [0, 1],
      ArrowUp: [0, -1],
      ArrowLeft: [-1, 0],
      ArrowRight: [1, 0],
    }[e.key];
    if (!delta || !current) return;
    e.preventDefault();
    const step = e.shiftKey ? 8 : 1;
    move(x + delta[0] * step, y + delta[1] * step);
    txt("state", frame.getAttribute("aria-label"));
  };
  let dragCount = 0;
  function fileDrag(e) {
    return e.dataTransfer && Array.from(e.dataTransfer.types).includes("Files");
  }
  window.addEventListener("dragenter", (e) => {
    if (fileDrag(e)) {
      e.preventDefault();
      dragCount++;
      $("drop").hidden = false;
    }
  });
  window.addEventListener("dragover", (e) => {
    e.preventDefault();
    if (fileDrag(e)) e.dataTransfer.dropEffect = "copy";
  });
  window.addEventListener("dragleave", () => {
    dragCount = Math.max(0, dragCount - 1);
    if (dragCount === 0) $("drop").hidden = true;
  });
  window.addEventListener("drop", (e) => {
    e.preventDefault();
    dragCount = 0;
    $("drop").hidden = true;
    if (!$("rawDialog").open) chooseFile(e.dataTransfer.files);
  });
  translate();
  navigate();
})();

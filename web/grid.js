"use strict";

// The geographic panel is ordered by zone and then by clear-cover bin.
// Rows in each image are the six-by-six crop positions in the original TIFF.
function makeGridReport({
  $,
  el,
  txt,
  fmt,
  t,
  pct,
  summaryStat,
  note,
  source,
  rates,
}) {
  const { sites, chips, panels, metrics, lead, primary } = source;
  const delta = (i) => 1 - chips[i][0] / chips[i][1];
  const siteGains = sites.map((row) => row.saving);
  const siteMin = Math.min(...siteGains),
    siteMax = Math.max(...siteGains);
  const losses = chips
    .map((_, i) => i)
    .filter((i) => delta(i) < 0)
    .sort((a, b) => delta(a) - delta(b));
  const noRepeats = chips.filter((c) => c[3] === 4096 && c[4] === 4096).length;
  const zones = {
    AF: ["Africa", "非洲"],
    AS: ["Asia", "亚洲"],
    NA: ["North America", "北美洲"],
    OC: ["Oceania", "大洋洲"],
    SA: ["South America", "南美洲"],
  };
  const siteName = (i) => sites[i].id.split("__")[0];
  const clearLabel = (i) =>
    String(i * 20) + "–" + (i < 4 ? (i + 1) * 20 - 1 : 100) + "%";
  const fullLabel = (i) =>
    siteName(i) +
    " · " +
    t(...zones[sites[i].zone]) +
    " · " +
    sites[i].clear +
    "%" +
    t(" clear", " 晴空");
  const short = (v) => fmt(v * 100, 1) + "%";
  const siteCell = [],
    chipCell = [];
  const picked = "aria-pressed";
  let selected = source.file_contrasts.worst[0];
  const siteIndex = () => Math.floor(selected / 36);
  const label = (k) =>
    ({
      "full-53": "SwathPack · Grid",
      "full-89": t("Refit · seed 89", "重新训练 · 种子 89"),
      "full-167": t("Refit · seed 167", "重新训练 · 种子 167"),
      "spatial-53": t("Spatial fit", "仅空间信息"),
      "median-53": t("No neural predictor", "去掉神经网络"),
      "spatial-median-53": t("Spatial · no network", "仅空间信息 · 无网络"),
      "scale-53": t("Uncertainty only", "仅保留尺度"),
      "location-53": t("Center only", "仅保留位置"),
      "no-gates-53": t("Without gates", "去掉门控"),
      "no-offset-53": t("Without offset", "去掉偏置修正"),
      prior: t("Analytic prior", "解析先验表"),
      "eurosat-v1": "SwathPack · EuroSAT",
      plain: t("Plain + JPEG XL", "原值 + JPEG XL"),
      shift: t("Shift + JPEG XL", "右移 + JPEG XL"),
      grid: t("Grid masks + JPEG XL", "网格掩码 + JPEG XL"),
      spectral: t("Spectral + JPEG XL", "光谱变换 + JPEG XL"),
      "jxl-v1": t("Fixed 16-bit JPEG XL", "定长 16 位 JPEG XL"),
      select: t("JPEG XL · best of four", "JPEG XL · 四选一"),
    })[k] || k;
  function options(previous) {
    const pick = $("subset");
    const names = {
      all: t("All 150 locations", "全部 150 个地点"),
      seen_zones: t("Zones in training", "训练涉及的地区"),
      unseen_zones: t("New zones", "未参与训练的地区"),
    };
    for (const key of Object.keys(zones))
      names["zone_" + key] = t(...zones[key]);
    for (let i = 0; i < 5; i++)
      names["bin_" + i] = t("Clear ", "晴空 ") + clearLabel(i);
    pick.replaceChildren(
      ...Object.keys(panels).map((k) => new Option(names[k], k)),
    );
    const group = el("optgroup");
    group.label = t("Single location", "单个地点");
    for (let i = 0; i < sites.length; i++)
      group.append(new Option(siteName(i), "site:" + i));
    pick.append(group);
    pick.value = Array.from(pick.options).some((o) => o.value === previous)
      ? previous
      : "all";
  }
  function row(key) {
    const single = key.startsWith("site:");
    const v = single ? sites[Number(key.slice(5))] : panels[key];
    return {
      bytes: v.bytes,
      count: single ? 36 : v.sites * 36,
      interval: v.interval,
    };
  }
  function table(row) {
    const n = fmt(row.count),
      saving = pct(1 - row.bytes[lead] / row.bytes[primary]);
    const interval = row.interval
      ? " · " +
        t("95% interval ", "95% 区间 ") +
        row.interval.map(pct).join("–")
      : "";
    txt(
      "tableIntro",
      t(
        n +
          " files. Grid saves " +
          saving +
          " against the four-way selector" +
          interval +
          ". Shorter bars mean fewer bytes.",
        "共 " +
          n +
          " 个文件。与 JPEG XL 四选一相比，Grid 节省 " +
          saving +
          interval +
          "。条形越短，文件越小。",
      ),
    );
  }
  function navigateCells(e, list, pos, stride) {
    const steps = {
      ArrowLeft: -1,
      ArrowRight: 1,
      ArrowUp: -stride,
      ArrowDown: stride,
      Home: -pos,
      End: list.length - 1 - pos,
    };
    if (!Object.hasOwn(steps, e.key)) return;
    e.preventDefault();
    const k = Math.max(0, Math.min(list.length - 1, pos + steps[e.key]));
    list[k].click();
    list[k].focus({ preventScroll: true });
  }
  function cell(list, index, choose, stride) {
    const b = el("button");
    b.onclick = choose;
    b.onkeydown = (e) => navigateCells(e, list, index, stride);
    list.push(b);
    return b;
  }
  function highlight(b, on) {
    b.setAttribute(picked, String(on));
    b.tabIndex = on ? 0 : -1;
  }
  function showChip() {
    const i = siteIndex();
    for (let j = 0; j < 36; j++) {
      const k = i * 36 + j,
        v = delta(k),
        b = chipCell[j];
      const title = t("Chip ", "小块 ") + j + " · " + pct(v);
      b.title = title;
      b.setAttribute("aria-label", title);
      b.classList.toggle("loss", v < 0);
      b.classList.toggle("highGain", v >= 0.087);
      b.style.setProperty(
        "--gain",
        String(v < 0.087 ? 0.13 + 3.05 * v : 0.6 + 3.65 * (v - 0.087)),
      );
      b.textContent = v < 0 ? "−" : String(j);
      highlight(b, k === selected);
    }
    const [leadBytes, ref, method, m, c] = chips[selected];
    const gain = delta(selected),
      negative = gain < 0;
    const info = $("chipReadout");
    const j = selected % 36;
    const col = j % 6,
      row = Math.floor(j / 6);
    const amount = el(
      "strong",
      pct(Math.abs(gain)) +
        t(negative ? " larger" : " smaller", negative ? " 更大" : " 更小"),
    );
    amount.className = negative ? "negative" : "positive";
    const title = el(
      "b",
      t("Chip ", "小块 ") + j + " · (" + col + ", " + row + ")",
    );
    const baseline = label(["plain", "shift", "grid", "spectral"][method]);
    const points = t("Retained 20 m / 60 m points", "20 米 / 60 米保留点数");
    info.replaceChildren(
      title,
      amount,
      el("span", "TIFF · " + fmt(source.source_bytes / source.files) + " B"),
      el("span", "Grid · " + fmt(leadBytes) + " B"),
      el("span", baseline + " · " + fmt(ref) + " B"),
      el("span", points + " · " + fmt(m) + " / " + fmt(c)),
    );
    const rank = losses.indexOf(selected);
    txt(
      "lossIndex",
      rank < 0
        ? t("See losses", "查看反例")
        : t("Next loss", "下一个反例") +
            "  " +
            (rank + 1) +
            " / " +
            losses.length,
    );
  }
  function showSite() {
    const i = siteIndex(),
      site = sites[i];
    $("siteSelect").value = String(i);
    siteCell.forEach((b, j) => highlight(b, j === i));
    txt(
      "siteName",
      siteName(i) + " · " + site.clear + "%" + t(" clear", " 晴空"),
    );
    $("siteName").title = site.id;
    txt("siteDiff", t("Saves ", "节省 ") + pct(site.saving));
    showChip();
  }
  function choose(position) {
    selected = position;
    showSite();
    $("subset").value = "site:" + siteIndex();
    rates();
  }
  function chooseSite(i) {
    const base = i * 36;
    let worst = base;
    for (let j = 1; j < 36; j++)
      if (delta(base + j) < delta(worst)) worst = base + j;
    selected = worst;
    showSite();
  }
  function sync() {
    const key = $("subset").value;
    if (key.startsWith("site:")) {
      const next = Number(key.slice(5));
      if (next !== siteIndex()) chooseSite(next);
    }
  }

  function map() {
    const select = $("siteSelect");
    select.replaceChildren(
      ...sites.map((_, i) => new Option(fullLabel(i), String(i))),
    );
    const setSite = (i) => {
      chooseSite(i);
      $("subset").value = "site:" + i;
      rates();
    };
    select.onchange = () => setSite(Number(select.value));
    $("nextLoss").onclick = () =>
      choose(losses[(losses.indexOf(selected) + 1) % losses.length]);
    $("bestFile").onclick = () => choose(source.file_contrasts.best[0]);
    const rows = $("siteMap");
    rows.replaceChildren(el("span", t("Clear", "晴空")));
    for (let bin = 0; bin < 5; bin++) rows.append(el("span", clearLabel(bin)));
    siteCell.length = 0;
    for (const zone of Object.keys(zones)) {
      const name = el("b", zone);
      name.title = t(...zones[zone]);
      rows.append(name);
      for (let bin = 0; bin < 5; bin++) {
        const group = el("div");
        for (let k = 0; k < 6; k++) {
          const i = siteCell.length,
            v = sites[i];
          const b = cell(siteCell, i, () => setSite(i), 30);
          b.title = fullLabel(i) + " · " + pct(v.saving);
          b.setAttribute("aria-label", b.title);
          b.style.setProperty(
            "--site",
            String(0.16 + (0.84 * (v.saving - siteMin)) / (siteMax - siteMin)),
          );
          group.append(b);
        }
        rows.append(group);
      }
    }
    if (!chipCell.length)
      for (let j = 0; j < 36; j++) {
        const b = cell(chipCell, j, () => choose(siteIndex() * 36 + j), 6);
        $("chipMap").append(b);
      }
    txt("gainRange", short(siteMin) + "–" + short(siteMax));
    txt(
      "caseHint",
      t(
        "Sites are grouped by zone and scene-wide clear fraction. Choose one to see its 36 files and the table below. Each orange minus marks a larger file. The grid starts on the worst case. Indices start at zero. Arrow keys move between cells.",
        "按地区和整幅晴空比例分组。选择地点可查看 36 张切片和下方对比表。橙色减号表示该切片压缩后更大。初始显示最差反例，编号从零开始，可用方向键移动。",
      ),
    );
    showSite();
  }
  function render() {
    const all = panels.all;
    const cost = source.model_cost;
    txt(
      "scopeLabel",
      t("2020 holdout · Grid profile", "2020 留出集 · Grid 模型"),
    );
    txt(
      "evidenceIntro",
      t(
        "After training on 2019 CloudSEN12 scenes, Grid produced smaller files in total at every test location in 2020. The control encodes each file four ways with lossless JPEG XL, keeps the shortest result and pays one byte for the choice.",
        "Grid 在 2019 年 CloudSEN12 影像上训练。按地点合计，2020 年的每个测试地点都节省了空间。对照组用四种无损 JPEG XL 方案分别压缩每张图，取最小的结果，再加一个字节标记所选方案。",
      ),
    );
    $("headline").replaceChildren();
    summaryStat(
      t("Total saving", "总体节省"),
      pct(all.saving),
      t("95% interval ", "95% 区间 ") + all.interval.map(pct).join("–"),
    );
    summaryStat(
      t("Bits per band sample", "每个波段样本的位数"),
      fmt(metrics[lead].bits_per_sample, 3),
      t("Selector ", "四选一 ") + fmt(metrics[primary].bits_per_sample, 3),
    );
    summaryStat(
      t("Smaller files", "更小的文件数"),
      fmt(metrics[primary].file_wins_ties_losses[0]) +
        " / " +
        fmt(source.files),
      fmt(losses.length) + t(" files cost more bytes", " 张单图更大"),
    );
    map();
    $("benchmarkNotes").replaceChildren();
    note(
      t("Where did the model lose?", "哪里输给了对照组"),
      t(
        "All " +
          losses.length +
          " losses had no repeat lines in any of the three band groups. This also describes " +
          (noRepeats - losses.length) +
          " wins, including the strongest one. It is a pattern seen after testing. It cannot establish why an individual file grew.",
        losses.length +
          " 张反例的三组波段都没有能整行或整列跳过的位置。但同类图里还有 " +
          (noRepeats - losses.length) +
          " 张取得了优势，其中包括表现最好的一张。这是测试后发现的关联，不能据此断定单张图变大的原因。",
      ),
    );
    note(
      t("What the neural network adds", "神经网络带来了多少收益"),
      t(
        "With the learned gates, correction and scale removed, we recalibrated frequencies while keeping the geometry and spectral predictor. The full model saved " +
          pct(metrics["median-53"].saving_by_lead) +
          " against that control. Seed 53 was fixed in advance. Another seed used slightly fewer bytes.",
        "去掉学习到的门控、修正量和尺度，保留网格处理与光谱预测，并重新标定频率。完整网络相对这组对照少用 " +
          pct(metrics["median-53"].saving_by_lead) +
          " 的字节。主模型事先固定为种子 53，另一个种子的总文件略小。",
      ),
    );
    note(
      t("Transfer and adaptation", "迁移与重新训练"),
      t(
        "The original EuroSAT profile lost the previous transfer check. Grid uses different data, a new predictor and a new test panel. Its " +
          panels.unseen_zones.sites +
          " sites in Oceania and South America are in zones absent from the new fits. They saved " +
          pct(panels.unseen_zones.saving) +
          " together. This sample gives equal weight to the 25 strata in site counts.",
        "原版 EuroSAT 模型在上次跨来源测试中失利。Grid 更换了训练数据、预测器和测试样本。大洋洲与南美洲未参与新版训练和验证，这两个地区的 " +
          panels.unseen_zones.sites +
          " 个新地点共节省 " +
          pct(panels.unseen_zones.saving) +
          "。测试按 25 个分层等量选取地点。",
      ),
    );
    note(
      t("Model cost and uncertainty", "模型开销与不确定性"),
      t(
        "Each derived 64 × 64 TIFF includes a 196-byte header. Original containers and margins are outside this study. Adding the " +
          fmt(cost.bytes) +
          "-byte model once leaves " +
          pct(cost.charged_once_saving) +
          " savings. At the observed mean sizes it takes " +
          cost.first_strict_saving_files_at_mean +
          " files to break even. The 95% interval resamples whole locations " +
          fmt(source.draws) +
          " times within strata. Extra panels are descriptive.",
        "每张 64 × 64 派生 TIFF 含 196 字节文件头。原始容器和边缘不计入实验。一次计入 " +
          fmt(cost.bytes) +
          " 字节模型后仍节省 " +
          pct(cost.charged_once_saving) +
          "。按实测平均大小，从第 " +
          cost.first_strict_saving_files_at_mean +
          " 张开始净节省。95% 区间在各层内按整个地点重采样 " +
          fmt(source.draws) +
          " 次。分组结果仅作描述。",
      ),
    );
  }
  return { label, options, row, table, sync, render, lead, primary };
}

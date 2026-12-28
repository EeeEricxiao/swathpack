# SwathPack

**用整数神经网络无损压缩 13 波段卫星影像。** 选中一个像素，就能追到模型给出的预测、它在码流中的概率区间，以及解码时读了哪些字节。可以逐字节还原整份 TIFF，也可以只读覆盖目标区域的图块。命令行和浏览器共用同一套 Rust 编解码器。

[中文实验室](https://eeeericxiao.github.io/swathpack/?lang=zh) · [下载 0.2.0](https://github.com/EeeEricxiao/swathpack/releases/tag/v0.2.0) · [English](README.md) · [Grid 实验报告](grid/study/results.md) · [复现指南](REPRODUCE.md) · [码流格式](grid/FORMAT.md)

[![Verify](https://github.com/EeeEricxiao/swathpack/actions/workflows/verify.yml/badge.svg)](https://github.com/EeeEricxiao/swathpack/actions/workflows/verify.yml)
[![MIT](https://img.shields.io/badge/license-MIT-256554)](LICENSE)

[![山脊影像的两种压缩结果与中心像素。红波段实测值为 1,484，预测值为 1,689.5](docs/preview.png)](https://eeeericxiao.github.io/swathpack/?lang=zh)

先打开**山脊**，切到**信息量**，用方向键移动十字线。坐标 (128, 128) 的 B04 红波段预测值是 1,689.5，实际值是 1,484。[这个读数为什么需要约 8.11 位？](grid/FORMAT.md#one-red-sample) 再换到**河流**，看看哪个模型生成的文件更小。所有操作在本地完成，下载[单文件版实验室](https://github.com/EeeEricxiao/swathpack/releases/download/v0.2.0/swathpack-lab.html)后也能离线使用。

## 为什么要做两套模型

第一套模型在 EuroSAT 上表现很好，换到 CloudSEN12 后，50 个地点压出的文件总量都比 JPEG XL 大。查看原始读数时，我们发现同一行像素在几个波段上完全重复，在另一些波段上却有变化。原来的编码器只有在 13 个波段同时重复时才能省掉这一行。

于是有了第二套模型 Grid。它在新来源上训练，把波段分成三组，各自寻找完全重复的行列。预测一个单元格时，编码器根据它实际覆盖的区域，对已经解码的波段求均值。均值只参与预测，原始读数仍逐个精确还原。

![两套神经模型与 JPEG XL 在三组数据上的体积比较，统一换算成每个波段样本的位数](grid/study/figures/profiles.svg)

| 实验 | 数据 | 完整文件结果 |
| --- | --- | --- |
| [EuroSAT MS](https://eeeericxiao.github.io/swathpack/?lang=zh#evidence) | 按地理区域留出的 5,139 份 TIFF | 每个波段样本 **3.419 位**，比使用相同拟合滤波器的 JPEG XL 少 **14.18%**，配对 95% 区间为 **13.78–14.51%** |
| [第一次跨来源测试](https://eeeericxiao.github.io/swathpack/?lang=zh#transfer) | 原权重不变，CloudSEN12 的 50 个地点、1,800 份裁片 | 文件总量是 16 位 JPEG XL 的 **2.78 倍** |
| [Grid 新地点测试](https://eeeericxiao.github.io/swathpack/?lang=zh#grid) | 另外 150 个地点、5,400 份裁片 | 每个波段样本 **2.190 位**，比逐图从四种 JPEG XL 方案中挑最小文件少 **7.22%**，配对 95% 区间为 **7.05–7.38%** |

三行的来源、文件准备方式和对照方案不同，请在行内比较。前两组结果都影响了 Grid 的开发，只有最后一行用于评价它在新地点上的表现。训练和验证分别取自 2019 年的 300 个和 45 个地点。我们先[锁定方案与模型](grid/study/freeze.json)，再从同一数据分片取出 2020 年的测试影像。每个地点生成 36 张不重叠的 64 × 64 裁片，统一封装为带 196 字节文件头的 TIFF。结论范围限于这种产品和采样条件。

* **哪些文件变大了？** Grid 共用 78,719,436 字节，对照共用 84,842,379 字节。对照也能用相同的跨波段变换，每张图额外花 1 字节记录选择。150 个地点各自汇总后均节省空间，但有 [10 张单图变大](grid/study/results.md#where-the-network-lost)，其中 9 张来自同一地点。训练和验证都没覆盖到的两个大区共有 60 个测试地点，节省了 7.16%。
* **神经网络贡献多少？** 保持格式不变，改用中值预测并重新校准概率表，Grid 比这个对照少用 9.23% 的字节。与单独训练的纯空间模型相比，Grid 节省 9.03%。原版 EuroSAT 模型相对仅保留滤波器的方案节省 17.19%，相对验证集选出的普通 JPEG XL 方案节省 29.48%。[Grid 消融实验](grid/study/results.md) · [原版结果](study/results.md)
* **传模型是否划算？** 把 94,224 字节的 Grid 权重计入一次，新测试集仍节省 7.11%。按这一批文件的平均大小，单发 Grid 权重需 84 份文件才开始净节省，两套一起发需 158 份。EuroSAT 上双方各计一次参数后节省 14.12%。只发一张平均大小的 EuroSAT 图并附上参数，原版模型共需 107,088 字节，混合对照只需 27,797 字节。以上都没计算程序本身。

## 在终端试用

把[对应平台的压缩包](https://github.com/EeeEricxiao/swathpack/releases/tag/v0.2.0)解压到空目录。程序内置两套模型，附两份样例、用法和校验值。Windows PowerShell 下使用 `.\swathgrid.exe`。预编译文件未做代码签名。

```sh
./swathgrid info ridges.swp
./swathgrid unpack ridges.swp ridges.tif
./swathgrid pack ridges.tif again.swp
./swathgrid --profile eurosat pack ridges.tif alternate.swp
./swathgrid crop 63 63 128 128 ridges.swp window.raw
./swathgrid check river.swp
```

山脊样例的原始 TIFF 有 1,704,132 字节，Grid 压到 233,057 字节，EuroSAT 模型压到 852,381 字节。区域解码会输出 425,984 字节。把左上角从 (63, 63) 挪到 (64, 64)，同样大的窗口只需解码 4 个图块，原位置要解码 9 个。在 25 幅完整的 512 × 512 影像上，单线程解码整图的中位耗时为 908.81 毫秒，读取单个图块内的 32 × 32 窗口为 13.87 毫秒。测试使用 Core Ultra 9 275HX，数据已在内存中。[窗口实验](grid/study/results.md#region-reads)

默认编码会尝试两套模型，保留完整文件更小的一份，因此会增加计算量和峰值内存。只想编码一次时，在 `pack` 或 `raw` 前加 `--profile grid` 或 `--profile eurosat`。解码器根据文件中的模型编号自动选择。0.1 版只支持 EuroSAT 模型。程序不会覆盖现有输出文件。[命令与校验值](USAGE.md)

**输入与隐私。** 输入采用小端无符号 16 位整数，像素内按 B01 到 B12、B8A 的顺序交错排列。程序可读取条带连续且未压缩的兼容经典 TIFF，或用 `raw WIDTH HEIGHT` 读取无头数组。其他处理流程产生的数据可能压缩效果较差。原生版解码上限 512 MiB，浏览器版上限 8 MiB，每轴最多 4,096 像素。恢复出的元数据可能带有位置，请在分享前检查。CRC 用于发现意外损坏，不提供身份认证。格式仍在实验阶段，请保留原件和对应模型。

## 一个 Grid 图块如何编码

1. **找出重复单元。** 对每个 64 × 64 图块提取共同的低位零，记录相邻行列的精确重复关系，用参考波段差分拟合有符号 Q5 系数。掩码和系数都计入文件大小。
2. **预测概率分布。** 四个通过 PyTorch 量化感知训练得到的网络均为 64 → 48 → 32 → 4。整数门控在三种估计之间分配权重，再预测中心修正量和尺度。解码器仅凭图块头和已经恢复的读数即可重建全部特征。[第一版模型](FORMAT.md)使用拟合滤波器组和更小的网络。
3. **精确记录误差。** 从 560 组固定分布里挑一组驱动按字节归一化的 rANS。小误差用符号和若干低位表示，离群点保留完整读数。如果压缩结果超过原始像素大小，就存原始像素和一个标记字节。
4. **核对输入输出。** 每个图块同时保存压缩数据和恢复数据的 CRC。整图解码检查全部数据，区域解码检查目录及涉及的图块。独立的 Python 解码器已经逐份恢复 [5,400 份 Grid 测试文件](grid/study/records/test-joint-conformance.csv)和 [5,139 份原版 EuroSAT 测试文件](study/records/conformance.csv)，并核对原文件摘要。

## 从源码核对结果

原生构建需要 Rust 1.85 或更新版本，无第三方 crate。[可执行的 Rust 示例](grid/examples/profiles.rs)会比较两套模型并逐字节检查区域输出。安装 Python 3.12 和 NumPy 就能重算已记录的统计结果，无须下载影像。

```sh
cargo test --manifest-path grid/Cargo.toml --locked --offline --all-features
cargo run --manifest-path grid/Cargo.toml --locked --offline --release --example profiles
python -m pip install numpy==2.4.6
python -m research.scores
python -m transfer.report
python -m grid.research.lock
python -m grid.research.scores validation test
```

[重跑 Grid 评测与多种子训练](grid/REPRODUCE.md) · [构建网页实验室](REPRODUCE.md#check-the-lab) · [复现 EuroSAT](REPRODUCE.md#repeat-the-eurosat-comparisons) · [演算一次熵解码](grid/FORMAT.md#one-red-sample)

## 许可与来源

源码和训练权重使用 [MIT 许可证](LICENSE)。四张验证集示例来自 [EuroSAT MS](https://zenodo.org/records/7711810)，© 2023 Patrick Helber，遵循[数据集 MIT 条款](web/EuroSAT-LICENSE.txt)。另外两张示例和截图使用 [CloudSEN12+](https://doi.org/10.57760/sciencedb.17702) 的 CC0 发布版中 2019 年的验证数据。Contains modified Copernicus Sentinel data 2015–2018 and 2019。前一个区间是 EuroSAT 可能的采集年份，单张图的具体年份未知。[完整来源和声明](NOTICE.md)

# SwathPack

**用 84 KB 的整数神经网络模型无损压缩 13 波段卫星影像。** 模型用 PyTorch 做量化感知训练，命令行和浏览器共用 Rust 编解码器。取出一个矩形区域时，只需解码与它相交的图块。

[中文实验室](https://eeeericxiao.github.io/swathpack/?lang=zh) · [下载 0.1.0](https://github.com/EeeEricxiao/swathpack/releases/tag/v0.1.0) · [English](README.md) · [文件格式](FORMAT.md) · [完整报告](study/results.md) · [复现实验](REPRODUCE.md)

[![在河流影像上选中一个像素，查看 13 个波段的读数、预测值和估计编码位数](docs/preview.png)](https://eeeericxiao.github.io/swathpack/?lang=zh)

打开实验室，选“信息量”，用方向键移动十字线，观察水面和岸边的预测误差。还可以切换波段、下载 `.swp` 并重新打开，逐字节还原 TIFF。计算在浏览器本机完成。四张示例取自 EuroSAT 验证集。显示时做了对比度拉伸，编码使用原始整数。下载[单文件离线版](https://github.com/EeeEricxiao/swathpack/releases/download/v0.1.0/swathpack-lab.html)后可直接打开。

## 哪些影像适合它

在 26 个未参与训练和验证的地理网格、共 5,139 份 EuroSAT MS 原始 TIFF 上，SwathPack 连同元数据平均每个波段样本占 **3.419 位**。

| 比较对象 | SwathPack 少用的总字节比例 |
| --- | ---: |
| 共用行列去重、插值滤波器的 JPEG XL 组合方案 | **14.18%** |
| 验证集上选定的常规无损 JPEG XL | 29.48% |
| 保留学习滤波器和熵编码器，关闭神经网络 | 17.19% |

第一行是测试前锁定的主对照。按地理网格做 20,000 次配对重采样，95% 区间为 **13.78% 至 14.51%**。第三行能更直接地衡量神经网络带来的收益。三个独立种子的完整模型分别用 3.419、3.420 和 3.434 位。所有配置都实际生成了压缩文件，并检查能否完整还原。

**换一个数据源，结论会反过来。** 在 CloudSEN12 的 50 个地点上，原模型生成的文件总量是常规 JPEG XL 的 **2.78 倍**，每个地点都更大。这个实验从影像内部取了 1,800 块数据，统一封装成 TIFF。部分波段有大量完全重复的行列，现有算法只有在 13 个波段同时重复时才能把它们省掉。使用其他处理流程生成的影像时，建议先用有代表性的小样本实测。

![并列比较两种数据来源。EuroSAT 上 SwathPack 用 3.419 位，CloudSEN12 上用 7.356 位。两侧的坐标均从零开始](study/figures/rates.svg)

[按地理网格或地表类别看主结果](https://eeeericxiao.github.io/swathpack/?lang=zh#evidence) · [按地区、晴空比例或地点查看跨来源结果](https://eeeericxiao.github.io/swathpack/?lang=zh#transfer) · [测试前的评测方案](study/measurement.md)

上述结果假设收发双方已持有模型。整批只传一次模型和对照滤波器时，主测试仍节省 14.12%。若单独发一张图且接收方没有模型，平均需要 107,088 字节，对照方案连同滤波器约需 27,797 字节。按这批图的平均大小估算，需要 23 张才能抵消额外的模型成本。

## 在电脑上试用

从[发布页](https://github.com/EeeEricxiao/swathpack/releases/tag/v0.1.0)下载所在系统的压缩包，解压到空目录。包内有命令行程序、内嵌模型、河流示例、使用说明、许可和校验清单。预编译程序未做代码签名。

```powershell
.\swathpack.exe info river.swp
.\swathpack.exe unpack river.swp river.tif
.\swathpack.exe pack river.tif again.swp
.\swathpack.exe check again.swp
.\swathpack.exe crop 12 8 20 16 river.swp crop.raw
```

在 Linux 和 macOS 上把命令名换成 `./swathpack`。示例恢复后应为 107,244 字节，重编码后仍为 24,135 字节。裁剪坐标从左上角的零开始，得到的 20 × 16 × 13 个无符号 16 位读数占 8,320 字节。程序拒绝覆盖已有输出。

* `pack` 支持单页小端经典 TIFF，13 个无符号 16 位通道按像素交错，整行条带相邻且未压缩，左上原点。`raw 宽 高 输入 输出` 接收没有文件头的同样布局。
* 模型按 EuroSAT 的 B01 至 B12、最后 B8A 排列。浏览器支持还原后最大 8 MiB、单边最长 4,096 像素的文件，命令行允许还原后最大 512 MiB。
* 文件头、尾部和地理标签都会保留。分享之前请检查位置等信息。CRC-32 用于发现意外损坏，无法验证发送者身份。请保留原件、备份和所用模型。

## 实现细节

每个图块最大 64 × 64 像素。编码器先去掉完全重复的行列。对经过插值的六个波段，先编码间隔一个像素的锚点，再按顺序补齐水平和垂直细节。64 组 Q14 定点滤波器为不同的可用邻域提供初始预测。

四个 48 → 32 → 16 → 2 的整数网络分别预测粗网格、平滑波段、全分辨率波段和细节位置的中心与尺度。解码端只需要已经恢复的读数。560 行离散概率表驱动 rANS 熵编码。偏差过大的样本直接传原始 16 位，整个图块压缩后若更大，就改用原始像素和一个标记字节。

独立的 [NumPy 解码器](research/reference.py) 还原了主模型的 5,139 个测试文件。[逐文件 SHA-256](study/records/conformance.csv) 与原始清单全部一致。演示中的 216,840 次预测也由 Python 重建，逐图块比对预测值、符号频数、附加位数和解码顺序。在 Core Ultra 9 275HX 单个工作线程上，64 × 64 图像的原生编码和解码中位耗时分别为 11.50 和 11.69 毫秒，未计磁盘读写和模型载入。

## 从源码核对结果

安装 Rust 后，核心代码可以离线构建。示例程序会取出跨越四个图块的矩形，并逐行核对原数据。

```sh
cargo test --locked --offline --all-features
cargo run --locked --offline --release -- check web/samples/river.swp
cargo run --locked --offline --release --example window
```

使用 Python 3.12 和 NumPy 可以直接重算汇总指标、检查示例流，无须下载训练数据或安装 GPU 工具链。

```sh
python -m pip install numpy==2.4.6
python -m research.scores
python -m transfer.report
python -m tools.trace
```

完整流程见[复现指南](REPRODUCE.md)。[格式说明](FORMAT.md)用真实测试文件演算第一个样本，也给出了分块目录、整数网络和熵解码的逐步定义。

## 许可与来源

源码和训练权重使用 [MIT 许可证](LICENSE)。四张示例及截图来自 [EuroSAT MS](https://zenodo.org/records/7711810)，© 2023 Patrick Helber，遵循[数据集 MIT 条款](web/EuroSAT-LICENSE.txt)。Contains modified Copernicus Sentinel data 2015–2018。这里给出的是可能的采集区间，单张图的具体年份未知。跨来源实验使用 [CloudSEN12+](https://doi.org/10.57760/sciencedb.17702)，原始影像单独下载。[完整来源和声明](NOTICE.md)

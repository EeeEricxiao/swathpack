# SwathPack

**Lossless neural compression for 13-band satellite images.** Pick a pixel and trace its prediction down to the bytes in the file. Restore the original TIFF, including metadata, or decode just the tiles that touch a window. The same integer Rust codec runs on a CPU and in WebAssembly.

[Try the lab](https://eeeericxiao.github.io/swathpack/?lang=en) · [Download 0.2.0](https://github.com/EeeEricxiao/swathpack/releases/tag/v0.2.0) · [中文](README.zh-CN.md) · [Grid results](grid/study/results.md) · [Reproduce](REPRODUCE.md) · [Bitstream](grid/FORMAT.md)

[![Verify](https://github.com/EeeEricxiao/swathpack/actions/workflows/verify.yml/badge.svg)](https://github.com/EeeEricxiao/swathpack/actions/workflows/verify.yml)
[![MIT](https://img.shields.io/badge/license-MIT-256554)](LICENSE)

[![The lab compares two models on a mountain scene and shows the measured red-band value of 1,484 beside a prediction of 1,689.5.](docs/preview.png)](https://eeeericxiao.github.io/swathpack/?lang=en)

Start with **Ridges**. Switch to **Bit cost** and move the crosshair with the arrow keys. At (128,128) the model expects 1,689.5 on B04. The original value is 1,484. [Follow those 8.11 estimated bits](grid/FORMAT.md#one-red-sample) through the entropy decoder. Try **River** and watch which model wins. Both run locally. The [single HTML file](https://github.com/EeeEricxiao/swathpack/releases/download/v0.2.0/swathpack-lab.html) also works offline.

## Why two models?

A model that compressed EuroSAT well failed on a second source. In that first transfer experiment, all 50 locations got larger than JPEG XL. Inspecting the samples revealed a clue. A row could repeat perfectly in some bands while its neighbors in other bands changed. The original encoder could only drop a row if all 13 bands agreed.

Grid learns on the second source and finds exact repeats separately in three families of bands. It predicts one cell at a time, using earlier bands averaged over the cell's actual footprint. The original samples remain exact.

![Profile sizes on EuroSAT, the first transfer study and the new geographic holdout, measured in bits per band sample](grid/study/figures/profiles.svg)

| Experiment | What was measured | Complete file result |
| --- | --- | --- |
| [EuroSAT MS](https://eeeericxiao.github.io/swathpack/?lang=en#evidence) | 5,139 geographically held-out TIFFs | **3.419 bits/sample**, **14.18%** smaller than JPEG XL with the same learned filters, paired 95% interval **13.78–14.51%** |
| [First transfer](https://eeeericxiao.github.io/swathpack/?lang=en#transfer) | Original model unchanged, 1,800 crops from 50 CloudSEN12 locations | **2.78×** the size of 16-bit JPEG XL |
| [Grid holdout](https://eeeericxiao.github.io/swathpack/?lang=en#grid) | New model, 5,400 crops from 150 different CloudSEN12 locations | **2.190 bits/sample**, **7.22%** smaller than per-file selection among four JPEG XL pipelines, paired 95% interval **7.05–7.38%** |

Compare within each row. The sources, file preparation and controls differ. The first two panels informed development of Grid. Only the last row measures its held-out performance. Grid was trained on 300 locations from 2019 and validated on 45 others. The [protocol and models](grid/study/freeze.json) were fixed before retrieving the 2020 holdout from one CloudSEN12 shard. Each location supplied 36 nonoverlapping 64 × 64 crops with a 196-byte study TIFF header. The study tests adaptation to that product and sampling scheme.

* **Which files lost?** Grid used 78,719,436 bytes against 84,842,379 for the selector, which could use the same spectral transform and paid one byte per file for its choice. Grid saved bytes at all 150 locations. [Ten files grew](grid/study/results.md#where-the-network-lost), nine from one location. Its saving on 60 locations in two zones absent from training and validation was 7.16%.
* **What did learning buy?** Grid saved 9.23% over the same format with a median predictor and recalibrated probability tables, and 9.03% over a separately trained spatial model. The original EuroSAT profile saved 17.19% over its filter-only version and 29.48% over a validation-selected plain JPEG XL configuration. [Grid controls](grid/study/results.md) · [Original study](study/results.md)
* **What if the receiver needs the model?** With the 94,224-byte Grid model counted once, the saving is 7.11% on the new holdout. At the observed mean file sizes, Grid needs 84 files to repay that cost, or 158 for both models. On EuroSAT, counting each side's parameters once leaves 14.12% savings. One average EuroSAT image plus its own model takes 107,088 bytes versus 27,797 with the hybrid's filters. Code distribution is excluded.

## Try the dual CLI

Extract the [archive for your platform](https://github.com/EeeEricxiao/swathpack/releases/tag/v0.2.0) into an empty directory. It includes both models in the executable, two samples, usage notes and checksums. On Windows use `.\swathgrid.exe` in PowerShell. Binaries are unsigned.

```sh
./swathgrid info ridges.swp
./swathgrid unpack ridges.swp ridges.tif
./swathgrid pack ridges.tif again.swp
./swathgrid --profile eurosat pack ridges.tif alternate.swp
./swathgrid crop 63 63 128 128 ridges.swp window.raw
./swathgrid check river.swp
```

The 1,704,132-byte Ridges TIFF packs to 233,057 bytes with Grid and 852,381 with EuroSAT. The crop contains 425,984 bytes. Change the origin from (63,63) to (64,64) and the same-size request touches four tiles instead of nine. On 25 full 512 × 512 scenes, median one-thread decode time was 908.81 ms for the whole image and 13.87 ms for a 32 × 32 window inside one tile. These are in-memory measurements on one Core Ultra 9 275HX. [Window benchmark](grid/study/results.md#region-reads)

The default encoder tries both profiles and keeps the shorter complete file. That costs extra CPU time and memory. For one pass use `--profile grid` or `--profile eurosat` before `pack` or `raw`. The reader selects by model ID. Version 0.1 reads only the EuroSAT profile. Existing output files are never overwritten. [Commands and checksums](USAGE.md)

**Input and privacy.** Use interleaved little-endian uint16 data, B01 through B12 followed by B8A. The CLI takes compatible classic TIFF files with adjacent uncompressed strips or headerless arrays via `raw WIDTH HEIGHT`. Other layouts or processing chains may compress poorly. Limits are 512 MiB decoded in the CLI and 8 MiB with up to 4,096 pixels per axis in the lab. Recovered metadata can include location information. Check before sharing. CRCs detect accidental changes and provide no authentication. Keep original data and the exact models while the format is experimental.

## Inside a Grid tile

1. **Find the grids.** On each 64 × 64 tile, factor out common low zero bits and record exact adjacent repeats. Fit signed Q5 slopes to guide-band differences. The file pays for every mask and coefficient.
2. **Estimate a distribution.** Four PyTorch predictors trained with quantization use the same 64 → 48 → 32 → 4 shape. Integer gates combine three estimates, then predict a center correction and a scale. Each feature is recoverable from side information and previously decoded words. The older [SWN1 profile](FORMAT.md) uses a learned filter bank and smaller networks.
3. **Encode the surprise.** One of 560 fixed distributions drives a byte-oriented rANS stack. A small residual uses a symbol plus low bits. An outlier carries the complete word. If a coded tile exceeds raw size it falls back to literal pixels and one tag.
4. **Verify both ways.** Every tile records packed and reconstructed CRCs. A full read verifies the entire archive. A crop checks the directory and the tiles it touches. Independent Python readers recovered all [5,400 Grid files](grid/study/records/test-joint-conformance.csv) and [5,139 original EuroSAT files](study/records/conformance.csv) against source digests.

## Build and verify

The native build needs Rust 1.85 or later and no third-party crates. [An executable Rust example](grid/examples/profiles.rs) compares the two models and checks the exact window bytes. Python 3.12 and NumPy suffice to recompute the recorded statistics without downloading imagery.

```sh
cargo test --manifest-path grid/Cargo.toml --locked --offline --all-features
cargo run --manifest-path grid/Cargo.toml --locked --offline --release --example profiles
python -m pip install numpy==2.4.6
python -m research.scores
python -m transfer.report
python -m grid.research.lock
python -m grid.research.scores validation test
```

[Reproduce Grid and refit all seeds](grid/REPRODUCE.md) · [Rebuild the lab](REPRODUCE.md#check-the-lab) · [Reproduce EuroSAT](REPRODUCE.md#repeat-the-eurosat-comparisons) · [Inspect one rANS step](grid/FORMAT.md#one-red-sample)

## License and imagery

Source and trained weights use the [MIT license](LICENSE). Four validation examples come from [EuroSAT MS](https://zenodo.org/records/7711810), © 2023 Patrick Helber, under the [dataset's MIT terms](web/EuroSAT-LICENSE.txt). The other two examples and the screenshot use 2019 validation data from the CC0 release of [CloudSEN12+](https://doi.org/10.57760/sciencedb.17702). Contains modified Copernicus Sentinel data 2015–2018 (possible EuroSAT acquisition window) and 2019. [Notices and credits](NOTICE.md)

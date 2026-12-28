# SwathPack

**Lossless compression for 13-band satellite images with an 84 KB integer model.** Train four quantization-aware predictors in PyTorch. Encode and decode with the same Rust code in a native program or an offline browser. Read any rectangle without reconstructing the rest of the raster.

[Open the lab](https://eeeericxiao.github.io/swathpack/?lang=en) · [Download 0.1.0](https://github.com/EeeEricxiao/swathpack/releases/tag/v0.1.0) · [中文](README.zh-CN.md) · [Format](FORMAT.md) · [Results](study/results.md) · [Reproduce](REPRODUCE.md)

[![Verify](https://github.com/EeeEricxiao/swathpack/actions/workflows/verify.yml/badge.svg)](https://github.com/EeeEricxiao/swathpack/actions/workflows/verify.yml)
[![MIT](https://img.shields.io/badge/license-MIT-256554)](LICENSE)

[![Inspect a river pixel, its 13 original band values, the predicted value and its information cost.](docs/preview.png)](https://eeeericxiao.github.io/swathpack/?lang=en)

Try **Bit cost** in the [lab](https://eeeericxiao.github.io/swathpack/?lang=en). Move the crosshair with the arrow keys, change bands, save the compressed file and reopen it. The worker runs a real encoder and decoder locally. For a network-free copy, save the [standalone HTML](https://github.com/EeeEricxiao/swathpack/releases/download/v0.1.0/swathpack-lab.html). The four bundled examples are from EuroSAT validation. The raw counts are untouched by the display stretch.

## Where it works

On 5,139 geographically held-out EuroSAT MS files, SwathPack takes **3.419 bits per band sample** including original TIFF metadata. The primary comparator uses the same line masks and fitted interpolation filters with a JPEG XL backend. SwathPack takes **14.18% fewer bytes** than that hybrid, with a 95% paired cell bootstrap interval of **13.78–14.51%**. The saving against a validation-selected plain JPEG XL configuration is 29.48%.

There is a sharp limit. With the same weights on 50 CloudSEN12 locations, SwathPack needs **2.78× as many bytes as JPEG XL**. The gap appears at every location. Many low-resolution channels contain exact repeats that a joint mask across all 13 bands cannot remove. Test a sample from your own processing chain.

![File rates on EuroSAT and an external set of derived CloudSEN12 images on the same scale](study/figures/rates.svg)

[Explore all 19 configurations](https://eeeericxiao.github.io/swathpack/?lang=en#evidence) · [Inspect the failed transfer](https://eeeericxiao.github.io/swathpack/?lang=en#transfer) · [Read the locked comparison](study/measurement.md)

Both rates assume a shared model. Charging both sides' parameters once leaves a 14.12% saving on EuroSAT. For a single average file plus its own model, SwathPack takes **107,088 bytes** against 27,797 bytes for the hybrid with its filters. At this mix of images the extra model cost breaks even at 23 files.

## Try it in a terminal

Each [platform archive](https://github.com/EeeEricxiao/swathpack/releases/tag/v0.1.0) contains the program, its built-in model, a packed river image, usage instructions, notices and checksums. Extract it into an empty directory. On Windows use `.\swathpack.exe` in PowerShell.

```sh
./swathpack info river.swp
./swathpack unpack river.swp river.tif
./swathpack pack river.tif again.swp
./swathpack check again.swp
./swathpack crop 12 8 20 16 river.swp crop.raw
```

The example restores a 107,244-byte TIFF and repacks to exactly 24,135 bytes. The crop contains 8,320 raw bytes. Outputs are created only at new paths. The binaries are unsigned. [Usage and example checksum](USAGE.md)

With Cargo and a source checkout, the following commands run offline.

```sh
cargo test --locked --offline --all-features
cargo run --locked --offline --release -- check web/samples/river.swp
cargo run --locked --offline --release --example window
```

[The window example](examples/window.rs) reads a rectangle that touches four of six tiles. `Archive::open` borrows the packed bytes and checks the directory. `window` validates only the tiles needed to reconstruct a region. `unpack` checks the entire file.

**Inputs.** Use interleaved unsigned 16-bit words in little-endian order. `pack` accepts a single compatible classic TIFF in adjacent, uncompressed strips. `raw WIDTH HEIGHT` accepts headerless arrays. The default model targets B01 through B12 followed by B8A. Arbitrary dimensions, edge tiles and opaque prefix and suffix bytes are supported within the decoded size limits. The CLI accepts up to 512 MiB. The lab accepts up to 8 MiB and 4,096 pixels per axis.

**Privacy and integrity.** The codec preserves all input bytes, including location metadata. Check before sharing. CRC-32 catches accidental changes and provides no authentication. Keep original data and the exact model. The format is experimental.

## Inside a tile

1. **Exploit sampling structure.** Compact exact adjacent row and column repeats with two masks. In six bands, code a coarse lattice before filling missing columns and rows. A bank of 64 Q14 filters predicts detail from available neighbors.
2. **Predict a distribution.** Four integer networks share a 48 → 32 → 16 → 2 shape. Each uses earlier bands, local geometry and previous samples to predict a center and a scale. The decoder rebuilds those features from values already in hand. No class label or coordinate is needed.
3. **Transmit the error exactly.** A table of 560 conditional distributions drives a byte-oriented rANS stack. A small residual uses a symbol plus low bits. Outliers carry the full word. If coding would grow the pixel payload, the encoder stores literal samples and one tag byte.
4. **Check both representations.** Every tile records packed and reconstructed CRCs. A separate [NumPy implementation](research/reference.py) decoded all 5,139 held-out streams and recovered every [original file digest](study/records/conformance.csv). The lab's predictions, probability masses, bit allocations and event ranks are also checked against [Python](tools/trace.py).

Holding the fitted filters and entropy format fixed, the complete model uses **17.19% fewer bytes** than the variant with no neural network. Three independent training seeds yield 3.419, 3.420 and 3.434 bits per sample. Median native encode and decode times are 11.50 and 11.69 ms per 64 × 64 image on one Core Ultra 9 275HX worker. See [methods, caveats and individual measurements](study/results.md).

## Verify without a training run

```sh
python -m pip install numpy==2.4.6
python -m research.scores
python -m transfer.report
python -m tools.trace
```

[Rebuild and reproduce](REPRODUCE.md) covers the CPU tests, Wasm build, control selection, CUDA refits, external data retrieval and all full-file comparisons. The [bitstream guide](FORMAT.md) walks through the first sample of a real conformance stream.

## License and data

Source and trained weights are [MIT licensed](LICENSE). The four examples and screenshot use [EuroSAT MS](https://zenodo.org/records/7711810), © 2023 Patrick Helber, under the [dataset's MIT terms](web/EuroSAT-LICENSE.txt). Contains modified Copernicus Sentinel data 2015–2018, a possible acquisition window with per-image years unavailable. The transfer study uses [CloudSEN12+](https://doi.org/10.57760/sciencedb.17702). Its original images are separate downloads. [Notices and complete attribution](NOTICE.md)

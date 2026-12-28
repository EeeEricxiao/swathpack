# SwathPack 0.2.0

This archive contains `swathgrid`, two embedded models, two packed examples, checksums and license notices. Both models are also in the [standalone browser lab](https://eeeericxiao.github.io/swathpack/). The native command needs neither Python nor network access. Prebuilt executables are unsigned.

## Compare the two examples

In the folder you extracted, run the following in a terminal. On Windows use `.\swathgrid.exe` in PowerShell in place of `./swathgrid`.

```sh
./swathgrid --version
./swathgrid info river.swp
./swathgrid check river.swp
./swathgrid unpack river.swp river.tif
./swathgrid pack river.tif again.swp
./swathgrid crop 12 8 20 16 river.swp crop.raw
./swathgrid check ridges.swp
./swathgrid unpack ridges.swp ridges.tif
./swathgrid pack ridges.tif smaller.swp
./swathgrid --profile eurosat pack ridges.tif alternate.swp
./swathgrid crop 63 63 128 128 ridges.swp window.raw
```

The river example is a 64 × 64 image with 13 bands and model ID `78770928`. The restored file has 107,244 bytes. Its SHA-256 is `6cc747d4d82503278f0c57ec135b0325f27c11a11eb22078110f469be63f551f`. The new archive should equal `river.swp`. The crop contains 8,320 bytes. Existing files are never overwritten. If a command is interrupted during output, check the destination before using it.

The second example, `ridges.swp`, has 256 × 256 pixels. Its Grid archive is 233,057 bytes using model ID `6d063305`. The EuroSAT model needs 852,381 bytes for the same image. Both recover a 1,704,132-byte TIFF with SHA-256 `0643362b22cf789ac9cc56519e8b19cb1d7e9b1f454cbe075d0f65f72ea5986c`. The 128 × 128 crop intersects nine tiles and yields 425,984 bytes. Change the origin from (63, 63) to (64, 64) and it intersects just four.

## Choose a model

Default encoding tries both models for the whole file. This uses more memory and CPU time. The smaller archive wins, with ties going to EuroSAT. Add `--profile grid` or `--profile eurosat` before `pack` or `raw` to force one pass. The Grid profile was trained on CloudSEN12 L1C. EuroSAT was trained on EuroSAT MS. Try representative files before choosing a profile. The file records the model ID. Readers from version 0.1 only understand the EuroSAT profile.

## Pack your own image

* `pack INPUT.tif OUTPUT.swp` accepts one classic little-endian TIFF with thirteen 16-bit unsigned channels. Samples must be interleaved, in uncompressed full-width strips with adjacent bytes, no predictor, top-left orientation. The raster must have a positive width and height. The program copies the prefix and suffix exactly, with no geotag interpretation.
* `raw WIDTH HEIGHT INPUT.raw OUTPUT.swp` accepts unsigned 16-bit little-endian words in row, pixel, channel order. There must be exactly `WIDTH × HEIGHT × 26` bytes. Unpacking returns exactly this layout.
* `unpack INPUT.swp OUTPUT` reconstructs and verifies every tile. Use the same file type as the original. `check INPUT.swp` checks all tiles and writes no output. `info INPUT.swp` checks the directory only.
* `crop X Y WIDTH HEIGHT INPUT.swp OUTPUT.raw` counts from the top left starting at zero. It decodes and checks only intersecting tiles, always returning raw interleaved pixels. The CLI still reads the input archive into memory.
* `--model FILE.swn` before a coding command loads just one SWN1 or SWN2 model, instead of the built-in pair. Recipients need the same model bytes. Keep the model with your archive.

The native decoded file limit is 512 MiB including metadata. The codec targets EuroSAT's stored channel order B01 through B12 followed by B8A. Other sources may compress poorly. Literal storage is available per tile.

**The bitstream retains location data and all original metadata.** It provides no confidentiality or sender authentication. CRC-32 detects accidental damage. An input can contain opaque bytes. Only open reconstructed files from sources you trust. Keep the original and a separate backup.

## Credits

The river example recovers `River_2216.tif` from [EuroSAT MS](https://zenodo.org/records/7711810). © 2023 Patrick Helber. Contains modified Copernicus Sentinel data 2015–2018, a possible range with exact acquisition years unavailable. See `NOTICE.md`, `EuroSAT-LICENSE.txt` and `Rust-LICENSE-MIT.txt`. The source and weights are provided under the accompanying MIT license.

The ridges example is the central 256 × 256 crop of the 2019-12-04 acquisition of ROI_00295 from [CloudSEN12+](https://doi.org/10.57760/sciencedb.17702), Aybar et al. Contains modified Copernicus Sentinel data 2019. Credit the European Union and preserve the Sentinel data notice.

[Source, file format, evaluation and build instructions](https://github.com/EeeEricxiao/swathpack)

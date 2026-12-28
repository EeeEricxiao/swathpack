# SwathPack 0.1.0

This archive contains the command-line program, its embedded EuroSAT model, a losslessly packed example, checksums and license notices. You can use the same model from the [standalone browser lab](https://eeeericxiao.github.io/swathpack/). The native command needs neither Python nor network access. Prebuilt executables are unsigned.

## Try the example

In the folder you extracted, run the following in a terminal. On Windows use `.\swathpack.exe` in PowerShell in place of `./swathpack`.

```sh
./swathpack --version
./swathpack info river.swp
./swathpack check river.swp
./swathpack unpack river.swp river.tif
./swathpack pack river.tif again.swp
./swathpack crop 12 8 20 16 river.swp crop.raw
```

You should see a 64 × 64 image with 13 bands and model ID `78770928`. The restored file has 107,244 bytes. Its SHA-256 is `6cc747d4d82503278f0c57ec135b0325f27c11a11eb22078110f469be63f551f`. The new archive should equal `river.swp`. The crop contains 8,320 bytes. Existing files are never overwritten. If a command is interrupted during output, check the destination before using it.

## Pack your own image

* `pack INPUT.tif OUTPUT.swp` accepts one classic little-endian TIFF with thirteen 16-bit unsigned channels. Samples must be interleaved, in uncompressed full-width strips with adjacent bytes, no predictor, top-left orientation. The raster must have a positive width and height. The program copies the prefix and suffix exactly, with no geotag interpretation.
* `raw WIDTH HEIGHT INPUT.raw OUTPUT.swp` accepts unsigned 16-bit little-endian words in row, pixel, channel order. There must be exactly `WIDTH × HEIGHT × 26` bytes. Unpacking returns exactly this layout.
* `unpack INPUT.swp OUTPUT` reconstructs and verifies every tile. Use the same file type as the original. `check INPUT.swp` checks all tiles and writes no output. `info INPUT.swp` checks the directory only.
* `crop X Y WIDTH HEIGHT INPUT.swp OUTPUT.raw` counts from the top left starting at zero. It decodes and checks only intersecting tiles, always returning raw interleaved pixels. The CLI still reads the input archive into memory.
* `--model FILE.swn` before a coding command selects a different SWN1 file. Recipients need the same model bytes. Keep the model with your archive. The standard model is embedded here.

The native decoded file limit is 512 MiB including metadata. The codec targets EuroSAT's stored channel order B01 through B12 followed by B8A. Other sources may compress poorly. Literal storage is available per tile.

**The bitstream retains location data and all original metadata.** It provides no confidentiality or sender authentication. CRC-32 detects accidental damage. An input can contain opaque bytes. Only open reconstructed files from sources you trust. Keep the original and a separate backup.

## Credits

The example recovers `River_2216.tif` from [EuroSAT MS](https://zenodo.org/records/7711810). © 2023 Patrick Helber. Contains modified Copernicus Sentinel data 2015–2018, a possible range with exact acquisition years unavailable. See `NOTICE.md`, `EuroSAT-LICENSE.txt` and `Rust-LICENSE-MIT.txt`. The source and weights are provided under the accompanying MIT license.

[Source, file format, evaluation and build instructions](https://github.com/EeeEricxiao/swathpack)

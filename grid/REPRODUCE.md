# Reproduce the resolution-grid study

Work from the **repository root**, one directory above this file. Use a clean checkout with the checked-in line endings. Start with Python 3.12 in an activated virtual environment. Commands use the default Cargo output paths on Unix. On Windows add `.exe` when referring to an executable. The [main guide](../REPRODUCE.md) covers the first study, all tests and the WebAssembly build.

| Question | Required inputs | Check |
| --- | --- | --- |
| Do the length and interval calculations agree? | NumPy only | [Audit the tables](#audit-the-tables) |
| Can another decoder recover the shipped images? | CPU packages, Rust | [Replay the examples](#replay-the-examples) |
| Will the codecs give the published sizes? | 195 public TIFFs, CPU packages, Rust | [Measure the holdout](#measure-the-holdout) |
| Can the network be trained again? | 345 public TIFFs, Rust, PyTorch | [Fit the models](#fit-the-models) |
| Which profile does auto choose on earlier data? | Original study streams and both models | [Replay older inputs](#replay-older-inputs) |

## Audit the tables

```sh
python -m pip install numpy==2.4.6
python -m grid.research.lock
python -m grid.research.scores validation test
python -m grid.tools.revisit
python -m grid.tools.figures --check
python tools/check_docs.py
```

The [second inventory](study/freeze.json) covers 119 files and also checks the files in the [first inventory](../study/freeze.json). Its SHA-256 is `910690982fe66deade8ba8a38a1b0e368ef40a24b9a46693dad1a6c93ec5a009`. This verifies the recorded pre-test choices in this checkout. The [measurements](study/records/test.csv) and [paired bootstrap](research/scores.py) let you recalculate the comparison without any original images. This mode checks recorded lengths, IDs, source relationships and summary calculations. Rerunning the codecs requires the source images below.

## Replay the examples

Use Rust 1.91.1 as in [the build instructions](../REPRODUCE.md#rebuild-the-codec). There are no third-party Rust dependencies. Build both packages for the comparison. The first package supplies `swath-bench` for the original model. The second produces the dual CLI and the Grid research tools.

```sh
cargo build --locked --offline --release --all-features
cargo build --manifest-path grid/Cargo.toml --locked --offline --release --all-features
cargo run --manifest-path grid/Cargo.toml --locked --offline --release --example profiles
python -m pip install -r requirements/research.txt -r requirements/controls.txt
python -m grid.tools.examples --cli grid/target/release/swathgrid
python -m grid.tools.trace
python -m grid.tools.inspect_event web/samples/ridges.swp 128 128 3
```

The [Rust example](examples/profiles.rs) verifies both models, automatic selection, the restored TIFF and a window intersecting nine tiles. The separate [Python reader](research/reader.py) uses NumPy and Numba. It decodes the 32 tiles of [two validation examples](../web/samples), restores the 64 × 64 study headers and compares each result to the source SHA-256. It also checks 746,489 prediction events against [the trace inventory](tests/web-trace.json). The last command exposes one [worked transition](FORMAT.md#one-red-sample). Initial compilation of Numba functions can take several seconds. These Grid checks require neither PyTorch nor the third-party CCSDS source.

## Measure the holdout

The [source manifests](study/records) pin byte ranges and SHA-256s for individual TIFF members of [CloudSEN12 part 0000](https://huggingface.co/datasets/tacofoundation/cloudsen12/tree/f9490f7de11b4f387f72ef800e73ccbb754711de). The public server must support byte ranges. Downloads refuse an unexpected response or digest. Cache the checked files to repeat the rest offline. See the [selection protocol](study/selection.md) and [data credits](../NOTICE.md).

| Split | Year | Locations | TIFF bytes to fetch | Derived files |
| --- | ---: | ---: | ---: | ---: |
| Training | 2019 | 300 | 459,434,656 | 10,800 |
| Validation | 2019 | 45 | 69,341,095 | 1,620 |
| Test | 2020 | 150 | 230,873,618 | 5,400 |

Use new stream and measurement directories on the first run. The original comparison used NumPy 2.4.6, imagecodecs 2026.11.11 and libjxl 0.13.0. The scripts check these versions. Results on another build of an external codec may differ.

```sh
python -m grid.research.images download data/grid validation test
python -m grid.research.images verify data/grid validation test
python -m grid.research.prepare data/grid data/grid/streams validation test
python -m grid.tools.examples --cli grid/target/release/swathgrid --streams data/grid/streams/validation
python -m grid.research.run validation data/grid runs/grid/measure --workers 8
python -m grid.research.run test data/grid runs/grid/measure --workers 8
```

Each run makes 12 native and six external comparisons, including the per-file selector. The native tools write two sets of archives for independent decoding. Scene measurements also check full 512 × 512 rasters and windows. The last stage reconstructs each split's CSV, summary JSON and two independent conformance CSVs in `runs/grid/measure/records` and compares their bytes with the published copies. For the scene records it compares all fields except elapsed times. Check for all four `matched` lines per split. Expect fresh timings to vary.

The expected test total for `full-53` is **78,719,436** bytes. The four-way JPEG XL selector including its byte per file uses **84,842,379**. The [results](study/results.md) discuss overhead, speed and scope. The reported rate uses one prescribed model. The dual CLI defaults to trying two models per file, so for an exact Grid run use `swathgrid --profile grid pack`.

If you use `CARGO_TARGET_DIR`, pass `--bin-dir PATH_TO_RELEASE_DIRECTORY --old PATH_TO_SWATH_BENCH` to both measurement commands. To restart at a stage boundary, pass the remaining actions after `--only`, for example `--only readers scenes merge`. Stages are `native external readers scenes merge` in that order. Use a fresh working directory if partial files remain in a failed stage. Many writers deliberately refuse to replace an existing file.

### Repeat the control search

The measurements use the recorded validation winners. The following optional run repeats the 51 configurations on the same 90 validation chips, two per location. It writes separate timing records. Only the length and selection report is compared here.

```sh
python -m grid.research.tune data/grid/streams/validation runs/grid/tuning --workers 8
python -c "from pathlib import Path as P; assert P('runs/grid/tuning/tune.json').read_bytes() == P('grid/study/records/tune.json').read_bytes()"
```

### Derive the source manifests

This optional path reselects the locations from the 813,515-byte index and then locates TIFF members inside the selected records. It transfers more than direct downloads. Use another directory so that archived inputs remain separate. A local copy of the index can be passed to `panel` with `--index PATH`.

```sh
python -m pip install duckdb==1.4.4
python -m grid.research.panel
python -m grid.research.images derive data/reselected-grid train validation test --resume
python -m grid.research.images verify data/reselected-grid train validation test
```

## Fit the models

Training uses only the training and validation streams. Stage validation as in the previous section if needed. Skip the download and preparation of test data for a fit alone. Use the Rust research build and CPU packages above plus **one** PyTorch build. The recorded device was a GeForce RTX 5070 Ti Laptop GPU with PyTorch 2.11.0+cu128. The CUDA runs used `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Set it before starting Python.

```sh
# Bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
# PowerShell equivalent
# $env:CUBLAS_WORKSPACE_CONFIG=":4096:8"
python -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m grid.research.images download data/grid train
python -m grid.research.prepare data/grid data/grid/streams train
python -m grid.tools.refit data/grid/streams runs/grid/refit --all --exact
python -m grid.research.export runs/grid/refit
```

* Without `--all`, the wrapper runs the lead joint fit, its calibration and the associated controls. The full run adds two other seeds, a separate spatial fit and a second lead fit from scratch. See [training](study/training.md), [fit curves](study/records/fit-joint-53.json) and [repeat digests](study/records/repeat.json).
* Temporary observations for one mode take **5,454,189,552 bytes** in addition to images and streams. The wrapper removes its temporary features on exit. Use `--keep-features` for reuse and budget for both modes. The largest training group holds about 1.86 GB of observation bytes before work buffers. Only one group trains at a time.
* Pass `--tool PATH_TO_SWATHGRID_TOOLS` for another build location. Completed stages are checked before reuse. Choose a fresh output directory for an independent rerun. The wrapper writes only under your requested output path.
* `--exact` treats any different SWN2 model as a failure. Full mode also checks that nine artifacts agree across the two local lead fits. The final export check additionally compares recorded fit metadata and curves against the checkout for all runs. It expects the original environment.
* For CPU training use the [CPU wheel](../REPRODUCE.md#research-environment) instead and pass `--device cpu` without `--exact`. Different training hardware, kernels or libraries may change the learned parameters. The fixed-model integer decoder is independent of this training variability.

## Replay older inputs

This comparison is exploratory. Both the original EuroSAT test results and the original transfer failure had been seen when the second profile was designed. Use the staged outputs of the [EuroSAT test](../REPRODUCE.md#repeat-the-eurosat-comparisons) and [first transfer check](../REPRODUCE.md#repeat-the-external-check) with default paths.

```sh
python -c "from pathlib import Path; Path('runs/revisit').mkdir(parents=True, exist_ok=True)"
grid/target/release/swathgrid-bench grid/models/cloudsen12-v2.swn runs/study/streams/test 8 runs/revisit/eurosat-posthoc.csv runs/revisit/eurosat-posthoc
grid/target/release/swathgrid-bench grid/models/cloudsen12-v2.swn runs/study/transfer 8 runs/revisit/transfer-posthoc.csv runs/revisit/transfer-posthoc
python -m grid.tools.revisit --exports runs/revisit --workers 6
```

The verifier recovers all 6,939 archives with the separate reader and checks original image digests, both profiles' byte counts and the file-by-file choices. Without `--exports` it reconstructs the choices from published measurements only.

# Reproducing SwathPack 0.2.0

Choose a check by its inputs. Run from the repository root. Use fresh output names. The lab and native decoder need no network or Python dependencies. The scripts below use Python 3.12 and standard pip environments.

| Check | External inputs | Output |
| --- | --- | --- |
| [Inspect a file](USAGE.md) | None with a release archive | Restored TIFF or raw window |
| [Recompute statistics](#recompute-statistics) | NumPy | Test and validation summaries, timing and figure checks |
| [Rebuild the codec](#rebuild-the-codec) | Rust 1.91.1 | Native binaries and independent round trips |
| [Check the lab](#check-the-lab) | Node 24, Rust Wasm target, optional Playwright | Exact streams, prediction traces and offline UI checks |
| [Repeat the Grid study](grid/REPRODUCE.md) | CPU packages, 300.2 MB for validation and test | All 18 lengths per image and independent reader checks |
| [Repeat the EuroSAT comparisons](#repeat-the-eurosat-comparisons) | CPU packages, CCSDS source and EuroSAT MS | All 19 lengths and CRCs per image |
| [Fit the EuroSAT models](#fit-new-models) | Training inputs and PyTorch | Filters, checkpoints and portable models |
| [Repeat the external check](#repeat-the-external-check) | CPU packages, CCSDS source, 78.3 MB of public image data | Six profiles at 50 sites, with no model updates |

The first experiment, including its original transfer result, is preserved. The [Grid guide](grid/REPRODUCE.md) covers the new data, refits, JPEG XL search and independent decoding. Commands here check both studies and then give the original study's full replay.

## Recompute statistics

These commands run offline once NumPy is installed. The transfer report alone uses the standard library. No original images are needed for these checks.

```sh
python -m venv .venv
# Activate the environment before continuing.
# POSIX shell   . .venv/bin/activate
# PowerShell    .\.venv\Scripts\Activate.ps1
python -m pip install numpy==2.4.6
python -m transfer.report
python -m research.scores
python -m grid.research.lock
python -m grid.research.scores validation test
python -m grid.tools.revisit
python -m grid.tools.figures --check
python tools/figures.py --check
python tools/check_docs.py
python -m research.reference web/samples/river.swp reference.tif
python -m tools.trace
```

`research.scores` verifies membership, model IDs, row alignment and CRC fields, recomputes the 20,000 paired geographic resamples and checks the summaries against [per-file records](study/records). The SWN1 trace check reconstructs the 15 tiles in the twelve original examples and fixtures. It compares Python's tile payloads and 216,840 event records with the shared [trace fingerprints](tests/vectors/trace.json). These checks establish consistency of recorded results. Rerunning codecs on the original archive is a separate experiment.

## Rebuild the codec

The two Rust packages have no third-party crates. The root `swathpack` builds the original SWN1 CLI. The [release CLI](USAGE.md) is `swathgrid` from `grid/Cargo.toml` and reads both SWN1 and SWN2. Rust 1.85 is the declared minimum. The published experiments used Rust 1.91.1 on Windows x86-64. An existing installation of that toolchain is enough for an offline build. The installation commands require network access.

```sh
rustup toolchain install 1.91.1 --profile minimal --component clippy,rustfmt
cargo +1.91.1 fmt --all -- --check
cargo +1.91.1 clippy --locked --offline --all-targets --all-features -- -D warnings
cargo +1.91.1 test --locked --offline --all-features
cargo +1.91.1 build --locked --offline --release --all-features
cargo +1.91.1 fmt --manifest-path grid/Cargo.toml -- --check
cargo +1.91.1 clippy --manifest-path grid/Cargo.toml --locked --offline --all-targets --all-features -- -D warnings
cargo +1.91.1 test --manifest-path grid/Cargo.toml --locked --offline --all-features
cargo +1.91.1 build --manifest-path grid/Cargo.toml --locked --offline --release --all-features
cargo +1.91.1 run --manifest-path grid/Cargo.toml --release --offline --locked -- info web/samples/ridges.swp
cargo +1.91.1 run --release --offline --locked -- info web/samples/river.swp
cargo +1.91.1 run --release --offline --locked -- unpack web/samples/river.swp river.tif
cargo +1.91.1 run --release --offline --locked -- pack river.tif roundtrip.swp
python -c "from pathlib import Path as P; assert P('roundtrip.swp').read_bytes()==P('web/samples/river.swp').read_bytes()"
```

`--all-features` also builds `swath-samples`, `swath-bench`, `swathgrid-tools`, `swathgrid-bench` and `swathgrid-scenes` across the two packages. [CI](.github/workflows/verify.yml) builds a separate default-feature CLI, requests static CRT linkage for Windows, runs the NumPy fixtures, constructs an archive and exercises the freshly built program in a temporary directory. `python tools/package_cli.py --verify PATH.zip` verifies filenames, file permissions, checksums, embedded models, examples, licenses and platform type against the checkout. It never executes the archived program. Prebuilt executables are unsigned. SHA-256 inventory checks detect mismatches with the published bytes.

## Check the lab

The lab in [docs/index.html](docs/index.html) embeds its worker, the Wasm engine with both models, six interactive examples and three sets of measurements. The build requires a Rust toolchain with `wasm32-unknown-unknown` and SIMD128 enabled by [the build script](tools/compile_wasm.py). It has no npm runtime dependencies.

```sh
rustup target add wasm32-unknown-unknown --toolchain 1.91.1
cargo +1.91.1 test --locked --offline --manifest-path web/wasm/Cargo.toml
python tools/build_lab.py --check --extract shipped.wasm
node tools/check-wasm.mjs shipped.wasm
python tools/compile_wasm.py
node tools/check-wasm.mjs web/wasm/target/wasm32-unknown-unknown/release/swath_lab.wasm
```

Select Rust 1.91.1 in the current shell for the Python build script (`export RUSTUP_TOOLCHAIN=1.91.1` in Bash or `$env:RUSTUP_TOOLCHAIN="1.91.1"` in PowerShell). When `CARGO_TARGET_DIR` is set, use the module path printed by the script. Compiler and platform differences may change module bytes. Both modules must satisfy the same stream and trace tests. To make a separate HTML build, run `python tools/build_lab.py --wasm PATH_TO_MODULE --output local.html`.

```sh
python -m pip install playwright==1.66.1
python -m playwright install chromium firefox webkit
python tools/browser_check.py chromium
python tools/browser_check.py firefox
python tools/browser_check.py webkit
```

Linux machines without browser libraries may need Playwright's system dependencies. The tests open the checked-in single file directly. They reject unexpected HTTP requests and check local uploads, download hashes, corruption handling, keyboard navigation, both languages, sample values, both model profiles, exported windows, all three data panels and responsive sizes. Use `--deployed` to exercise the published Pages URL.

## Research environment

Use this environment for measurement or training after building all Rust features. Install just one of the two PyTorch variants below for training or the full test suite.

```sh
python -m pip install -r requirements/research.txt -r requirements/controls.txt
python -m pip install torch==2.11.0+cpu --index-url https://download.pytorch.org/whl/cpu
git clone --no-checkout https://github.com/joshuadarecullen/CCSDS-HSI-Compression.git vendor/ccsds
git -C vendor/ccsds checkout --detach 813e52364a3f094a44bbf543c9365ba5dcdb4de2
python -m pip check
python -m research.experiment verify
```

The archived GPU run used `torch==2.11.0+cu128` from `https://download.pytorch.org/whl/cu128` in place of the CPU wheel, CUDA 12.8 and a GeForce RTX 5070 Ti Laptop GPU. Native coding, reference decoding and codec comparisons use the CPU. External lengths depend on the builds of the codec libraries. The trial checks the CCSDS source and lookup table digest and refuses a mismatch with the [recorded versions](study/records/tune.json). This project makes no standards certification claim.

To run all Python tests, allow the native integration tests to locate the compiled binaries. With all four integration variables below set, the CPU environment runs 208 cases and skips six CUDA checks. The recorded GPU run passed all 214 cases.

```sh
# Bash
export PYTHONPATH=vendor/ccsds/src
export SWATH_CLI=target/release/swathpack
export SWATH_SAMPLES=target/release/swath-samples
export SWATHGRID_CLI=grid/target/release/swathgrid
export SWATHGRID_TOOLS=grid/target/release/swathgrid-tools
export NUMBA_NUM_THREADS=1 PROJ_NETWORK=OFF
python -m pytest -q -rs tests grid/tests
ruff check research tests transfer tools grid
ruff format --check research tests transfer tools grid
```

```powershell
# Windows PowerShell
$env:PYTHONPATH="vendor/ccsds/src"
$env:SWATH_CLI="target/release/swathpack.exe"
$env:SWATH_SAMPLES="target/release/swath-samples.exe"
$env:SWATHGRID_CLI="grid/target/release/swathgrid.exe"
$env:SWATHGRID_TOOLS="grid/target/release/swathgrid-tools.exe"
$env:NUMBA_NUM_THREADS="1"
$env:PROJ_NETWORK="OFF"
python -m pytest -q -rs tests grid/tests
```

## Repeat the EuroSAT comparisons

Download the original [multispectral archive](https://zenodo.org/records/7711810) only if needed. Expect 2,065,402,329 bytes, SHA-256 `eb0cf47380b0ff0dba68726bcb9184f8b261efcbb818d3d2b00b557ab0835b33`. The default location is `data/EuroSAT_MS.zip`. The downloader checks the published MD5 as well. To use an existing archive, omit the download and pass `--archive PATH` to the driver. The image archive and staged streams together occupy about 4.9 GB, before the optional training features.

```sh
python -m research.assets --download
python -m tools.reproduce stage
python -m tools.reproduce tune validation test --ccsds vendor/ccsds --workers 8
python -m tools.reproduce timing
python -m tools.reproduce cross --workers 8
```

* `stage` re-derives the membership file, independently checks geodesy and the buffers, then prepares only the training and validation images. It compares both pixel and prefix SHA-256 values for each split.
* `tune` measures 56 configurations on the 256-image validation panel. `validation` and `test` run eight native variants, nine external profiles and two matched controls. They compare the merged file lengths, checksums and summaries with the published files. `test` verifies [the pre-test inventory](study/freeze.json) before first staging the held-out images. These actions always measure the **published weights**.
* `timing` runs the fixed 256-chip, three-pass, single-worker procedure. Keep other computation idle. Elapsed times depend on the machine and are deliberately excluded from byte reproduction.
* `cross` invokes a new native CLI compression for every test image and decodes the result in Python. It checks the ordered file hashes against [conformance.csv](study/records/conformance.csv). This stage is CPU-intensive.

The [driver](tools/reproduce.py) runs each stage in a fresh process with the current Python interpreter. `--show` prints its commands without performing them. Use a fresh `--work PATH` instead of the default `runs/study` for a second run. Keep that directory consistent across stages. Outputs use new paths to avoid overwriting earlier work. Use `--bin-dir DIR` to select a different release directory. The driver accepts 1 to 16 workers. Lower the count if memory is limited.

## Fit new models

Start after `stage` in the same work directory. Reserve an additional 14 GB of temporary storage for the tap and feature files alone. The four training feature files contain 105,373,416 rows in total, at 56 bytes per observation. Validation uses separate samples. The linear control samples the same training positions with different features.

```sh
python -m tools.reproduce features
python -m tools.reproduce fit --seed 37
python -m tools.reproduce fit --seed 83
python -m tools.reproduce fit --seed 149
python -m tools.reproduce fit --seed 37 --repeat
```

`features` samples raw taps, fits the Q14 filter bank and extracts training, validation and linear-control rows. `fit` defaults to CUDA. The CPU path is available with `--device cpu`. The [training design](study/training.md) specifies the optimizer, seeds, validation selection, histogram smoothing and interventions. The primary seed produces the ablations as well. Each fit writes its own directory and compares exported model hashes against the repository. Use `--exact-fit` to require byte-identical models. The recorded same-machine check is documented [here](study/records/repeat-37.json). Changes of hardware, libraries and floating-point execution can change the trained bytes.

A fresh fit never replaces the embedded model or silently changes the benchmark. Try a new model explicitly on the same input. Decode with the same weights used to encode it.

```sh
target/release/swathpack --model runs/study/fit-37/deployed/full.swn pack river.tif local.swp
target/release/swathpack --model runs/study/fit-37/deployed/full.swn unpack local.swp local.tif
python -c "from pathlib import Path as P; assert P('river.tif').read_bytes()==P('local.tif').read_bytes()"
```

On Windows append `.exe` to the executable path if needed. The integer reader checks shape, coefficient support, sums, biases, frequencies and CRC. Keep the exact model file when storing archives long term.

## Repeat the external check

This stage is independent of EuroSAT download, staging and training. Use the same controls and binaries. See the [sampling rule](study/transfer-plan.md) and [separate data license](NOTICE.md). The ordinary path requires only standard-library HTTP range reads to fetch the 50 pinned TIFFs, totaling 78,276,620 bytes. It refuses full-file responses and verifies the SHA-256 of each file. No sign-in or dataset loader is used.

```sh
python -m transfer.source download data/cloudsen12
python -m tools.reproduce transfer --ccsds vendor/ccsds --workers 8
```

The driver runs a second pass through the compressed source data, reading TIFF tags and undoing Zstandard and horizontal prediction independently of the normal TIFF library. It checks every generated raster and reports redundant row and column positions. If staged EuroSAT validation pixels are present, it verifies their digest and repeats the diagnostic there.

To independently select the panel from the [pinned CloudSEN12 part](https://huggingface.co/datasets/tacofoundation/cloudsen12/tree/f9490f7de11b4f387f72ef800e73ccbb754711de), use the following optional path in a fresh folder. It reads the small part index and the selected nested records by range, extracts only the spectral TIFF members and compares the new manifest with [cloudsen12.csv](study/records/cloudsen12.csv). DuckDB is only needed for this derivation.

```sh
python -m pip install duckdb==1.4.4
python -m transfer.source derive data/reselected
python -m transfer.source verify data/reselected
```

Pass `--cloud data/reselected` to `tools.reproduce transfer` to use those inputs. To inspect the tabulated results without any of these dependencies, use `python -m transfer.report`.

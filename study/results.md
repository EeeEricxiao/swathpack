# When does an integer entropy model save space?

[Explore measurements](https://eeeericxiao.github.io/swathpack/?lang=en#evidence) · [Reproduction](../REPRODUCE.md) · [Wire format](../FORMAT.md) · [中文](../README.zh-CN.md)

The 84,332-byte EuroSAT model beats a comparator with the same interpolation filters and a JPEG XL backend by **14.18%** across 5,139 geographically held-out TIFFs. Move to CloudSEN12 with no refitting and the direction reverses. Even standard JPEG XL alone takes just **36%** of the bytes SwathPack needs on that panel.

![The two panels share a zero-based axis. SwathPack goes from 3.419 to 7.356 bits per sample while JPEG XL goes from 4.848 to 2.642.](figures/rates.svg)

Both studies count real files and require exact byte recovery. The EuroSAT study retains the original TIFF including metadata. The follow-up constructs individual TIFFs from image interiors, with a different header cost. Compare methods **within** a panel. The absolute difference between panels conflates processing, content, geography and packaging.

## One locked comparison

The [membership rules](protocol.md), [training design](training.md) and [measurement rules](measurement.md) record successive decisions. We selected `lift-jxl` on validation because giving JPEG XL the learned filters and reversible line masks improved its score considerably. [Commit ae5a942](https://github.com/EeeEricxiao/swathpack/commit/ae5a9428f4f36399092aac23d86c0b26c426a005) locks the code, models, selected controls and their validation records before held-out compression. This is a project history, without external registration.

| EuroSAT test | Complete bytes | Bits / band sample | Fewer bytes with full-37 |
| --- | ---: | ---: | ---: |
| Original TIFF | 551,126,916 | 16.112 | |
| **SwathPack · seed 37** | **116,942,733** | **3.419** | — |
| **Lifting + JPEG XL** | **136,271,476** | **3.984** | **14.18%** |
| Repeated-line masks + JPEG XL | 165,378,868 | 4.835 | 29.29% |
| JPEG XL | 165,825,941 | 4.848 | 29.48% |
| JPEG 2000 | 182,957,419 | 5.349 | 36.08% |
| JPEG-LS | 189,372,809 | 5.536 | 38.25% |
| CCSDS 123 · tuned hybrid | 190,585,072 | 5.572 | 38.64% |
| CCSDS 123 · fixed default | 208,631,706 | 6.099 | 43.95% |
| Horizontal delta + Zstandard | 221,780,254 | 6.484 | 47.27% |
| Bitshuffle + Zstandard | 264,657,644 | 7.737 | 55.81% |
| LERC | 279,961,940 | 8.185 | 58.23% |
| Zstandard | 355,155,320 | 10.383 | 67.07% |

Each file contains 64 × 64 × 13 samples and a 748-byte envelope. The rates include that envelope. Savings are one minus the ratio of total bytes. Profiles are selected once for the entire split. The [tuning log](records/tune.json) gives 56 profile lengths on each of 256 validation images. CCSDS measurements refer to [this software implementation](https://github.com/joshuadarecullen/CCSDS-HSI-Compression/tree/813e52364a3f094a44bbf543c9365ba5dcdb4de2) and its decoder. The lifting and mask wrappers are experimental formats with JPEG XL payloads.

The primary paired geographic bootstrap interval is **13.78% to 14.51%** at the 95% level. Each of 20,000 draws resamples 26 whole cells with replacement. Every test file was smaller under the lead model than under `lift-jxl`, as was every cell total. The file-level median saving was 14.32%. The weakest saving was 4.87% on `AnnualCrop_753.tif` and the strongest was 18.51% on `HerbaceousVegetation_1747.tif`.

### Geography matters

![Train, validation and test bins on the angular grid, with a separate point for savings in each test cell.](figures/geography.svg)

The retained splits contain 16,356 training images, 4,581 validation images and 5,139 test images. Three pilot images and the 921 remaining buffer exclusions are outside those sets. The closest training and test **centers** were 10,030 m apart. Separate cells and duplicate checks do not guarantee independent granules, acquisition times or landscapes. A chip-level bootstrap would treat neighbors as independent.

Cell sizes range from 1 to 1,265. Averaging the 26 cell savings with equal weight gives 14.18%. In a post hoc sensitivity check, removing just one cell at a time gives 14.00% to 14.25%. The two largest cells, `62/69` and `60/69`, account for 42.81% of test images. Removing both leaves 13.99% savings. These are finite-panel checks. The interval cannot represent uncertainty under a change of preprocessing.

[Regions and source digests](regions.csv) · [All byte counts and CRCs](records/test.csv) · [Cell and class totals](records/test-summary.json) · [Independent decoder hashes](records/conformance.csv)

## What the network contributes

| Fixed-format variant | Bytes | Bits / sample | Fewer bytes with full-37 |
| --- | ---: | ---: | ---: |
| Interpolation by nearest available anchors, no network | 191,792,789 | 5.607 | 39.03% |
| Fitted filters, no network | 141,216,713 | 4.129 | 17.19% |
| Scale output only | 138,055,200 | 4.036 | 15.29% |
| Location output only | 122,529,640 | 3.582 | 4.56% |
| Full prediction, analytic frequency prior | 117,117,814 | 3.424 | 0.15% |
| Full prediction, calibrated · seed 37 | 116,942,733 | 3.419 | — |
| Independent fit · seed 83 | 116,973,637 | 3.420 | 0.03% |
| Independent fit · seed 149 | 117,463,121 | 3.434 | 0.44% |

The clearest estimate of the network's role is the **17.19%** reduction against the fitted-filter control. Both sides use the same traversal, integer entropy machinery and training-derived tables calibrated for their own predictions. The comparison with lifting + JPEG XL changes the entropy coder as well. The larger effect from retaining the location output suggests that predicting the residual center is particularly valuable here. Each head was disabled after training. Jointly retraining a smaller model could give a different result.

![Checkpoint losses for the four networks and all three training seeds.](figures/training.svg)

The curves show the validation surrogate at integer predictions on a fixed sample of sites. The first point is ineligible for selection. The detail predictor for seed 149 is visibly less stable. We report the selected fit for every seed and keep the designated lead. Repeating seed 37 on the same Windows / RTX 5070 Ti Laptop GPU setup reproduced the serialized training log, uncalibrated weights and final [model digest](records/repeat-37.json). CUDA fitting can differ across software and hardware. Decoding a fixed file with a fixed model uses integer arithmetic throughout.

### Charging the model

A single average test image takes 22,756 bytes with the shared model. Sending the entire model along with that image brings the mean to **107,088 bytes**. The matched comparator with its bank takes 27,797 bytes. Standard JPEG XL takes 32,268 bytes. For one-off exchange, preinstallation makes a large difference.

Charging parameters once across all files gives 117,027,065 bytes against 136,272,756 for the matched comparator, a saving of 14.12%. The crossover is 23 images against that comparator or 9 against standard JPEG XL at the observed means. Actual collections can differ. We count parameter files separately from program code.

### Latency and correctness

| One CPU worker | Median | p95 | Original MiB/s |
| --- | ---: | ---: | ---: |
| Encode | 11.50 ms | 12.14 ms | 8.82 |
| Decode | 11.69 ms | 12.35 ms | 8.70 |

A release build on an Intel Core Ultra 9 275HX processed three passes over a fixed 256-file subset with loaded weights and inputs in memory. [Per-call times](records/timing.csv) and [pass medians](records/timing-summary.json) include parsing, allocation and consistency checks, with disk and model initialization excluded. No GPU was used to code these files. These figures do not compare runtimes across codecs.

All 97,641 test file and method pairs passed a full round trip. The native CLI then encoded all 5,139 lead examples again for decoding by a [separately implemented NumPy reader](../research/reference.py). Every reconstructed file matched its original source digest. The repository includes eight synthetic conformance streams and four validation examples for smaller checks.

## Failure on an external source

The [follow-up plan](transfer-plan.md) was committed [before the new measurements](https://github.com/EeeEricxiao/swathpack/commit/27ec897b692af8760da4d43b464e40b1a8c70cbe). It uses the same model and six frozen profiles. The public [CloudSEN12 panel](records/cloudsen12.csv) covers five regions outside Europe and five bins of clear-sky coverage. Each contributes two distinct locations. We take 36 non-overlapping 64 × 64 interiors per location, put B8A last and add the same 196-byte TIFF prefix to each. All **10,800** decompressions reproduced those derived files. This check omits the original GeoTIFF container, geotags and outer margins.

| Profile | Bytes | Bits / sample | Locations with smaller SwathPack totals |
| --- | ---: | ---: | ---: |
| JPEG XL | 31,651,307 | 2.642 | 0 / 50 |
| Line masks + JPEG XL | 31,680,107 | 2.644 | 0 / 50 |
| Lifting + JPEG XL | 56,345,635 | 4.703 | 0 / 50 |
| CCSDS 123 · tuned hybrid | 75,235,348 | 6.280 | 0 / 50 |
| **SwathPack** | **88,127,013** | **7.356** | — |
| Fitted filters, no network | 128,378,213 | 10.715 | 50 / 50 |

Across 50 locations, SwathPack needs **2.33× to 3.18×** the storage of standard JPEG XL. The pooled ratio is 2.78×. Removing the networks makes matters worse. Their contribution remains useful relative to the fitted-filter control, yet the codec as a whole loses at every site. Stratification is intended to expose failures and has no global prevalence interpretation.

We then [read the inputs a second way](../transfer/diagnose.py), extracting band names from the GDAL metadata, inflating individual Zstandard tiles and reversing horizontal differences. The reordered pixels agreed with all 1,800 derived images. [A post hoc audit](records/diagnostic.json) exposes two differences.

* Every single value in the new panel is divisible by four. None of the 4,581 EuroSAT validation images has this property across its entire raster.
* Removing adjacent repeated rows and columns jointly across all 13 channels drops **zero** positions here. Restricting this operation to the six 20 m bands or the three 60 m bands would drop 69.74% and 92.54% of their respective positions. EuroSAT validation gives 3.22% in all three cases. The current implementation stores one pair of line masks per tile. It cannot directly exploit repeats confined to a subset of channels.

A reversible layout tailored to interpolated images can hurt in this setting. Giving JPEG XL the lifting transform alone on top of the masks increases the rate from 2.644 to 4.703. These diagnostics do not separate the causal effects of quantization, resampling and scene content. For inputs from an unfamiliar processing chain, compare actual round trips on representative data before adopting this model.

[Transfer measurements](records/transfer.csv) · [Location totals and bins](records/transfer-summary.json) · [Interactive breakdown](https://eeeericxiao.github.io/swathpack/?lang=en#transfer) · [Data credits](../NOTICE.md)

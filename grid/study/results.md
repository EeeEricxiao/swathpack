# Grid results on new CloudSEN12 locations

[Examine the 5,400 files](https://eeeericxiao.github.io/swathpack/?lang=en#grid) · [Protocol](measurement.md) · [All measurements](records/test.csv) · [Reproduce](../REPRODUCE.md)

**Grid used 78,719,436 bytes against 84,842,379 for the JPEG XL selector.** That saves **7.22%** on the 150 new locations. The 95% paired interval is **7.05–7.38%**. Grid used **2.190 bits per band sample** including file overhead. All 18 profiles recovered every one of the 5,400 derived TIFFs byte for byte.

The change followed a real [transfer failure](../../study/results.md). The original model took 2.78 times the space of JPEG XL on an earlier CloudSEN12 panel. This study used that panel for development. Grid learned from other CloudSEN12 scenes and uses a different representation. It does not establish that a model can move to a new acquisition pipeline without adaptation.

## What we held out

The [study split](selection.md) uses 300 training and 45 validation locations from 2019, then 150 test locations from 2020. It draws from a single shard of the source dataset's training partition. This is a separate experiment with its own holdout. The first 50 regions and other acquisitions of those regions were excluded. The closest centers among the 495 new locations are over 100 km apart under the study chord metric. The split also separates Sentinel tile IDs and coarse geographic cells.

The [site commit](https://github.com/EeeEricxiao/swathpack/commit/9a408236a982f2791b30bfdf3511b58d5c16f993) preceded new imagery. The [locked methods and models](https://github.com/EeeEricxiao/swathpack/commit/f3eaf96502861f45257175540f0be30c68c62c23) preceded retrieval of the new test images. These are project records, with no independent registration. The [test commit](https://github.com/EeeEricxiao/swathpack/commit/77160977cb06d055c273248f37ce3ca6d3a2b567) adds source ranges, sizes, timing, cross-checks and summaries. Both [inventories](freeze.json) remain checked.

Each image supplies 36 nonoverlapping 64 × 64 × 13 crops with the 196-byte study header. The source rasters were reordered by channel. Source geotags, outer margins and original containers are excluded from the main comparison. The uncompressed files total 576,136,800 bytes. Their 5,400 distinct SHA-256 values have no exact matches in training, validation or the earlier transfer check. This test does not rule out similar terrain or shared atmospheric conditions.

## Complete-file sizes

The primary measure is one minus total Grid bytes divided by total selector bytes. Grid means `full-53` throughout. Wins, ties and losses compare Grid with each row, first by individual file and then by complete location. The denominator of the rate includes all 287,539,200 band values, including copies.

| Profile | Bytes | Bits / sample | Saving by Grid | Files W / T / L | Sites W / T / L |
| --- | ---: | ---: | ---: | ---: | ---: |
| `full-53` | 78,719,436 | 2.190 | — | 0 / 5400 / 0 | 0 / 150 / 0 |
| `full-89` | 78,731,509 | 2.190 | 0.02% | 2288 / 196 / 2916 | 53 / 1 / 96 |
| `full-167` | 78,702,681 | 2.190 | -0.02% | 2391 / 176 / 2833 | 64 / 0 / 86 |
| `spatial-53` | 86,535,190 | 2.408 | 9.03% | 5319 / 0 / 81 | 150 / 0 / 0 |
| `median-53` | 86,725,680 | 2.413 | 9.23% | 5400 / 0 / 0 | 150 / 0 / 0 |
| `spatial-median-53` | 95,618,420 | 2.660 | 17.67% | 5400 / 0 / 0 | 150 / 0 / 0 |
| `scale-53` | 83,710,231 | 2.329 | 5.96% | 5400 / 0 / 0 | 150 / 0 / 0 |
| `location-53` | 82,082,695 | 2.284 | 4.10% | 5400 / 0 / 0 | 150 / 0 / 0 |
| `no-gates-53` | 80,343,705 | 2.235 | 2.02% | 5114 / 8 / 278 | 148 / 0 / 2 |
| `no-offset-53` | 82,069,234 | 2.283 | 4.08% | 5400 / 0 / 0 | 150 / 0 / 0 |
| `prior` | 78,771,411 | 2.192 | 0.07% | 4171 / 257 / 972 | 126 / 0 / 24 |
| `eurosat-v1` | 260,038,141 | 7.235 | 69.73% | 5400 / 0 / 0 | 150 / 0 / 0 |
| `plain` | 92,934,642 | 2.586 | 15.30% | 5391 / 0 / 9 | 150 / 0 / 0 |
| `shift` | 92,421,920 | 2.571 | 14.83% | 5390 / 0 / 10 | 150 / 0 / 0 |
| `grid` | 91,227,151 | 2.538 | 13.71% | 5392 / 0 / 8 | 150 / 0 / 0 |
| `spectral` | 85,853,348 | 2.389 | 8.31% | 5400 / 0 / 0 | 150 / 0 / 0 |
| `jxl-v1` | 93,025,733 | 2.588 | 15.38% | 5391 / 0 / 9 | 150 / 0 / 0 |
| `select` | 84,842,379 | 2.361 | 7.22% | 5390 / 0 / 10 | 150 / 0 / 0 |

* **JPEG XL.** The [search](records/tune.json) tried 51 configurations on 90 validation chips. On test, `select` takes the shortest complete result among `plain`, `shift`, `grid` and `spectral` and pays one extra byte per file. The four paths won 4, 75, 285 and 5,036 times respectively. Lowercase `grid` in this table is the JPEG XL control using the same repetition masks. The `spectral` control also receives the fitted, transmitted lifting coefficients. `jxl-v1` is the earlier fixed-precision configuration. None pays for a SwathPack directory. See [exact layouts and efforts](measurement.md).
* **Neural contribution.** The `median-53` control keeps the shift, three masks, spectral predictor and entropy format. It disables the MLP, chooses a scale adjustment per group and refits frequencies on training events. The network saved **9.23%** against this control. The gates contribute 2.02% compared with disabling just the two gates. These interventions interact. Their savings cannot be added.
* **Spectral contribution.** A separate spatial-only fit saw identical retained targets. Compared with this refit, the joint model used 9.03% fewer bytes. It lost on 81 individual files. B03 has no preceding guides and produces the same fitted predictor in both seed-53 runs. The [training logs](records/fit-joint-53.json) and [spatial logs](records/fit-spatial-53.json) record surrogate losses, validation sample digests and selected steps.
* **Training variation.** All three joint rates round to 2.190. Seed 167 used 16,755 fewer bytes than the preselected seed 53. It stays a secondary run. Two fits of seed 53 on the same RTX 5070 Ti Laptop GPU agreed on [nine artifacts](records/repeat.json), including integer exports and calibration tables. This does not promise identical refits on different software or GPUs.

![Surrogate bits per retained validation event, comparing independent joint and spatial-only fits](figures/training.svg)

## Where the network lost

The median file saving was 7.21%. Ten files were larger than the selector. Nine were at ROI_03460 in South America and one at ROI_04302 in Asia. Those locations still saved 3.19% and 6.04% respectively in aggregate. The worst file, index 4509, used 26,364 bytes against 25,428. The best, index 2515 at ROI_06953, used 15,366 against 17,911. These zero-based indices are `36 × site + chip` in the [measurement file](records/test.csv).

All 5,400 chips had exactly two common trailing zeros. The model coded 130,279,698 events, or 45.31% of the original positions. The archives include 356,296 bytes of tile side information. No tile required literal storage. Both coarser grids exceeded their usual site counts on 180 chips from five sites. In 151 of those chips every group retained all 4,096 positions per band. All ten losses **and** the best win fall in this last group. That observation was made after testing. It cannot isolate the cause of the losses.

## Geographic variation

![Paired savings by zone and individual location, with each dot representing 36 files](figures/locations.svg)

Every location saves bytes in aggregate. The range across locations is 3.06–12.05%. Omitting each location in turn gives an overall saving between 7.18% and 7.25%. We used 20,000 paired bootstrap draws of whole locations within zone and clear-cover strata, with PCG64 seed 372020 for the main comparison. The [summary](records/test-summary.json) includes site totals, leave-one-out values and a digest of every draw matrix. The interval clears the prespecified zero threshold.

| Scope | Sites | Grid bytes | Selector bytes | Savings | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| `all` | 150 | 78,719,436 | 84,842,379 | 7.22% | 7.05% – 7.38% |
| `seen_zones` | 90 | 47,302,686 | 51,003,097 | 7.26% | 7.05% – 7.47% |
| `unseen_zones` | 60 | 31,416,750 | 33,839,282 | 7.16% | 6.89% – 7.40% |
| `zone_AF` | 30 | 15,126,843 | 16,250,458 | 6.91% | 6.62% – 7.20% |
| `zone_AS` | 30 | 16,079,916 | 17,384,623 | 7.50% | 7.17% – 7.84% |
| `zone_NA` | 30 | 16,095,927 | 17,368,016 | 7.32% | 6.89% – 7.79% |
| `zone_OC` | 30 | 15,677,729 | 16,924,708 | 7.37% | 7.07% – 7.65% |
| `zone_SA` | 30 | 15,739,021 | 16,914,574 | 6.95% | 6.52% – 7.35% |
| `bin_0` | 30 | 15,844,827 | 16,923,468 | 6.37% | 5.89% – 6.82% |
| `bin_1` | 30 | 16,230,194 | 17,556,237 | 7.55% | 7.14% – 8.02% |
| `bin_2` | 30 | 15,625,877 | 16,938,774 | 7.75% | 7.45% – 8.05% |
| `bin_3` | 30 | 15,326,644 | 16,498,213 | 7.10% | 6.75% – 7.43% |
| `bin_4` | 30 | 15,691,894 | 16,925,687 | 7.29% | 7.09% – 7.47% |

AF, AS and NA were represented in training. OC and SA were absent from fitting and validation. Those 60 sites saved 7.16% together. Bins follow the clear percentage on the full source image, from 0–19% through 80–100% in steps of 20. Only `all` is primary. The remaining panels are descriptive, without correction for multiple comparisons. Stratification gives equal site counts to the 25 cells. Actual deployment frequencies may differ and the intervals condition on the selected fit.

## Sharing the model

A decoder with the Grid model installed needs 78,719,436 bytes of test archives. Charging all **94,224** model bytes once to Grid and no parameters to the selector leaves **7.11%** saving. One average file plus a private model costs 108,802 bytes versus 15,712 for the selector. Using the observed mean difference gives a strict saving from **84 files** onward. Code distribution is excluded. Size and throughput are different tradeoffs.

The automatic encoder tries both SwathPack profiles and keeps the shorter complete file. Its model ID already occupies the same four bytes in either directory. Charging **both models** adds 178,556 bytes and leaves 7.01% saving here, with a mean crossover at 158 files. All 5,400 files here chose Grid. The main result uses Grid alone.

## Checking the old panels again

![Direct rates for both profiles and the study-specific comparator on the three panels](figures/profiles.svg)

We revisited the original 5,139 EuroSAT and 1,800 CloudSEN12 files **after** seeing their results. The new profile used 176,250,730 bytes on [EuroSAT](records/revisit-eurosat.csv) against 116,942,733 for the original model, losing on every file. It used 27,106,869 bytes on the [old CloudSEN12 panel](records/revisit-transfer.csv) against 88,127,013 for the original, winning on every file. On this earlier transfer panel it used 14.36% fewer bytes than the old fixed-precision JPEG XL control. Those crops influenced development.

[Each revisit record](../tools/revisit.py) joins a packed archive to the original TIFF SHA-256, source CRC, traversal position and old size. The new reader independently decoded all 6,939 files. Auto sizes for these studies are **derived from the two observed lengths** per file, choosing EuroSAT in a tie. Encoding twice costs extra processing and peak memory. The answer for a mixed or differently resampled image can differ from these homogeneous panels.

## Exact reconstruction and time

The [independent reader](../research/reader.py) recovered SHA-256-identical TIFFs from all 5,400 [joint](records/test-joint-conformance.csv) and 5,400 [spatial](records/test-spatial-conformance.csv) archives. The separate NumPy transform also refitted every transmitted slope and recovered each repetition mask. The [validation records](records/validation-summary.json) cover 1,620 additional files. Replaying those checks requires the original input images. Recomputing the totals and intervals needs only the tables.

The [size run](records/test-times.csv) used eight workers and recorded individual elapsed calls. Grid's per-file median was 15.11 ms encoding and 15.42 ms decoding. The four-way comparator spent a median 210.99 ms encoding and 3.65 ms decoding. Its encode measurement sums four profile calls and the choice. These measurements include the different Python and native wrapper costs, scheduling and host load. They do not estimate isolated library throughput or auto-encode speed.

### Region reads

For a separate one-thread test, we retained all 512 × 512 pixels of 25 scenes, one per stratum. Their interleaved raw rasters totaled 170,393,600 bytes and packed to 23,333,782 bytes. Median Grid encode and full decode times were 888.40 ms and 908.81 ms on an Intel Core Ultra 9 275HX. The in-memory directory check took a median 1.50 µs. Each scene produced 20 checked crop calls with rotated order. All 500 matched the corresponding source bytes.

![The same 32-pixel square touches either one or four tiles depending on its origin](figures/windows.svg)

| Top-left pixel | Shape | Tiles | Payload bytes across 25 scenes | Median per call |
| --- | --- | ---: | ---: | ---: |
| (144, 144) | 32 × 32 | 1 | 370,531 | 13.87 ms |
| (176, 176) | 32 × 32 | 4 | 1,469,683 | 55.63 ms |
| (128, 128) | 128 × 128 | 4 | 1,469,683 | 55.87 ms |
| (160, 160) | 128 × 128 | 9 | 3,324,253 | 126.01 ms |

The two middle windows use the same four tiles even though one returns 16 times as many pixels. The [log](records/test-scenes.csv) records each operation. Timings include allocation and tile checks, with disk I/O, loading the model and validation against the source excluded. The command-line tool reads the entire archive into memory. The lab opens and validates the whole file before a region request. The tile counts describe **decoding work**, with no network or disk bandwidth claim.

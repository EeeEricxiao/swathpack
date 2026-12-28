# Locked measurement plan

This plan follows the [spatial split](protocol.md) and [fit specification](training.md). We recorded it locally after validation, before staging the held-out pixels. This is a commit-order record within one project. No external registration or blinding service was involved.

## Primary comparison

On all 5,139 retained EuroSAT test files in 26 geographic cells, compare the total bytes emitted by **full-37** with **lift-jxl**. Report a positive saving when the following quantity is positive.

```text
1 − sum(full-37 bytes) / sum(lift-jxl bytes)
```

We chose this challenge after development. On the 4,581 validation chips the strongest standard codec produced 161,065,375 bytes. Giving it the same fitted linear filters and sampling structure brought the total down to 130,188,778. That smaller total is the reason for using the augmented codec in the primary comparison. The lead model produced 110,972,860 bytes. Validation results are available [per image](records/validation.csv) and [by group](records/validation-summary.json).

Count a complete file, including every transmitted header and integrity field. Each original has 748 bytes before the 64 × 64 × 13 uint16 raster. Use 53,248 band samples per file even if exact line repeats are removed for coding. For every codec require the reconstructed TIFF and original to compare equal as byte strings. No use of partial results or dropping difficult files. No changing the primary comparison based on the test results.

In the main score, programs, profile selections and shared model parameters are already at the receiver. Separately charge the full 84,332-byte model once for SwathPack and the 1,280-byte bank once for lift-jxl. Charge no model to standard JPEG XL. Report the case of a single file plus the entire applicable model, as well as the number of files needed to break even at the observed mean file sizes. This last calculation describes an average mix of images.

## Codec choices

Select the 256 validation IDs with the smallest SHA-256 digests of the UTF-8 string `SwathPack/dev/v1/{id}`. Measure all 56 [profiles](../research/controls.py) on this subset, requiring a complete round trip for each. Within each external family choose the lowest byte total, breaking ties by profile name. Use exactly that choice for every file. Also retain the fixed 16-bit CCSDS default. [The tuning record](records/tune.json) contains each trial length, the profiles and the versions. Running the selected profiles on the whole development split reproduced the corresponding tuning lengths.

| External family | Fixed profile | Details |
| --- | --- | --- |
| JPEG XL | jpegxl-vertical-9 | 13 bands stacked vertically, lossless, effort 9 |
| JPEG 2000 | jpeg2k-native-5 | Raw J2K codestream, reversible, 13 components, MCT off, five resolutions |
| JPEG-LS | jpegls-vertical | Lossless, bands stacked vertically |
| LERC | lerc-vertical | Level zero with the same stacking |
| CCSDS 123.0-B-2 implementation | ccsds-hybrid-3-early | Hybrid entropy coder, three prior bands, wide neighborhood, v_min = −3 and t_inc = 128 |
| CCSDS fixed | ccsds-default | Sample-adaptive, three prior bands, 16 bits, v_min = −1 and t_inc = 64 |
| Zstandard | zstd-19 | Complete original TIFF |
| Differencing and Zstandard | delta-19 | Bandwise horizontal differences modulo 65,536, zigzag, low and high byte planes |
| Bitshuffle and Zstandard | bitshuffle-19 | Bitshuffle over band-first uint16 values |

Every profile except plain Zstandard carries a four-byte little-endian length and the exact original prefix. For delta and bitshuffle this envelope is inside the compressed frame. Other profiles carry it ahead of the image codestream. J2K, JPEG-LS and the selected hybrid CCSDS encoding use the smallest sufficient unsigned bit depth with a minimum of nine bits, carried in their codestreams. Image dimensions, axis conventions and profile are common to the receivers. Standard external streams incur no additional per-tile CRC surcharge.

The CCSDS runs use [one open-source implementation at a pinned commit](https://github.com/joshuadarecullen/CCSDS-HSI-Compression/tree/813e52364a3f094a44bbf543c9365ba5dcdb4de2). Its source and coding-table digest is checked at run time. A successful round trip means its own decoder recovers the data. Standards certification, interoperability with flight hardware and all possible parameterizations are outside this experiment.

### Matched controls

[Two additional adapters](../research/matched.py) use the selected lossless JPEG XL configuration. Each removes only lines that repeat exactly across all 13 bands and transmits both 64-bit masks.

* **trim-jxl** gives the remaining stacked bands to a single encoder.
* **lift-jxl** also applies the same phase selection and learned Q14 filter bank as SwathPack. For the six interpolated planes, leave even/even anchors alone. Replace each detail by the folded, signed modular difference from the rounded prediction. Encode the other seven bands, the anchors, the horizontal details and the vertical details as four independent JPEG XL stacks. Transmit one byte of phase information and three 32-bit lengths. The decoder inverts the lifting order, reassembles the planes, expands both masks, and restores the original envelope. A compacted axis shorter than two falls back to trim-jxl based solely on the transmitted masks.

This hybrid isolates a strong interpolation advantage of this particular dataset. Its filter bank was fitted on training data. It never uses neural weights. It is an experimental outer format containing JPEG XL streams. The separate standard JPEG XL row measures the untransformed input with the same envelope convention.

### Secondary comparisons

Use the seven additional SwathPack models already specified in [training](training.md), including two full refits, the analytic prior, individual heads and non-neural controls. Keep the originally designated seed 37. The direct filter-only comparison retains the entropy format, spatial features and training-derived histograms, making it useful for studying the incremental neural contribution. Comparing against lift-jxl changes the entropy backend too. It does not identify a neural effect by itself.

## Statistical unit and checks

For the primary comparison, sum bytes per cell. Sort the cells by longitude-bin index and then latitude-bin index. Use NumPy PCG64 seed 75109 to sample 20,000 rows of 26 cell indices with replacement using int64. Each sampled cell contributes every image and both measurements. Recompute the ratio of sums for each draw. Report the 2.5th and 97.5th percentiles with linear interpolation. Reuse these paired draws for descriptive secondary comparisons. No claim of independent chips, uniform cell size, family-wise coverage or globally independent scenes. The split separates centers and removes duplicate arrays. It cannot ensure that entire acquisition dates or source granules are disjoint.

Also report chip and cell win/tie/loss counts, an unweighted mean of cell-level savings, per-class byte totals, worst individual images and sensitivity to the two refits. Use one verified coding of each deterministic profile per file for sizing, preserving length and CRC-32 in the public table. Require **all test chips** to pass an additional reconstruction through [independent Python and NumPy code](../research/reference.py) from new native CLI encodings. Store the packed and recovered SHA-256 digests for this check.

## Timing

Use a release build with the ordinary target settings and overflow checks. Run the [native harness](../src/bin/swath-bench.rs) with one worker and loaded weights. Select 256 test chips by increasing SHA-256 digest of `SwathPack/speed/v1/{id}`. Run three passes in that order, warming up on the first image three times before each pass. Run this stage separately from the other benchmark workers.

Record each encode and decode with a monotonic clock. Include TIFF parsing, model inference, entropy coding, allocation for results, and format integrity checks in their respective directions. Exclude disk access, model loading, construction of the input slice, and the final external equality comparison. Pool all 768 times in each direction, with median, 95th percentile and total original MiB divided by the sum of elapsed seconds. Report individual pass medians too. These timings describe this native implementation on one machine. No cross-language speed ranking is intended.

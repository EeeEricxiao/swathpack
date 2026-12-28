# Data boundary and measurement plan

SwathPack targets exact recovery of uint16 samples and their enclosing supported GeoTIFF. The primary question is how many **actual bytes** the learned codec needs on geographic regions excluded from development. It is a small-chip experiment. These data have already been resampled onto a common grid. Results cannot be interpreted as rates for raw instrument telemetry.

## Source and early inspection

Use the [multispectral EuroSAT release](https://zenodo.org/records/7711810) with 27,000 13-band images. Keep the original stored channel order. The RGB JPEG archive is a different dataset. The use of integer GeoTIFF avoids introducing any new quantization stage. File names and class labels are for identification and descriptive reporting. Neither class nor geographic metadata may be a conditioning input to the entropy model.

Before setting this boundary we read the first 256 KiB of the public ZIP to confirm its layout. Three complete files were visible. We inspected integer ranges, differences and local correlations in `Forest_2230.tif`, `Forest_1739.tif` and `Forest_343.tif`. These engineering examples and their 10 km neighborhoods are excluded from scoring.

## Spatial split before training

1. Read image centers from GeoTIFF scale and tiepoint tags. Transform UTM coordinates to WGS84 longitude and latitude. Mark any missing or inconsistent coordinate information as a data error. Assign each center to a global cell spanning three degrees of longitude and two degrees of latitude. Use `floor((lon + 180) / 3)` and `floor((lat + 90) / 2)` in that order, with degrees as the input unit.
2. Hash the ASCII string `SwathPack/regions/v1/{ix}/{iy}` with SHA-256. Interpret the first eight bytes as an unsigned big-endian number and take the remainder modulo 10. Buckets 0 and 1 are test, bucket 2 is validation, all others train. Do not rebalance cells for class, terrain or model performance.
3. Remove the three pilot images, all centers within 10,000 m of a pilot, and any repeated full pixel arrays after the first in sorted path order. Measure separation using Euclidean distance between WGS84 Earth-centered, Earth-fixed points at ellipsoidal height zero. Keep all other test centers. Remove validation centers within 10,000 m of a retained test center. Remove training centers within 10,000 m of any retained validation or test center. Verify minimum distances, unique pixel hashes and disjoint cells after filtering.
4. Publish membership, counts and hashes before fitting. Use the training subset for all learned parameters, tables and feature selection. Use validation for design decisions, checkpoints and ablations. Freeze the primary codec, weights, controls and scoring rules before the first test compression. Whole-collection integrity checks before that point concern metadata and equality of pixel arrays only.

The three pilot pixel hashes are also on the exclusion list regardless of path order or coordinates.

## Evaluation unit

Each chip is coded independently. The decoder may use a frozen, common model. It may not use neighbors from the archive, future samples unavailable in the declared order or the original TIFF. Include all control words, headers, tables carried in the stream, integrity checks and preserved TIFF bytes. Also report the shared model cost separately and charged once to the full test collection. A fallback counts at its real encoded size. Require byte equality for every reconstruction, including small or difficult cases.

Report bits per original band sample, total bytes, relative change against strong conventional controls, and the distribution by geographic group. Bootstrap geographic cells as whole clusters, keeping every chip in a sampled cell. Do not count individual pixels, channels or model seeds as independent geographic observations. A later measurement plan will fix codec versions, a single primary contrast, repetitions and seed before test access. Compression and decompression throughput are separate measurements. No use of the class labels for prediction is intended.

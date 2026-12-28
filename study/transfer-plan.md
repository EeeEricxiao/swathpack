# A second source with no refitting

This is an exploratory follow-up to the [locked EuroSAT comparison](measurement.md). It asks whether the same deployed model and its filters help on separately prepared Sentinel-2 data. We defined this panel after seeing the primary results and inspecting metadata, before measuring these images. Its outcomes cannot change the EuroSAT model, test or comparator.

## Panel

Use the first L1C part of [CloudSEN12 on Hugging Face](https://huggingface.co/datasets/tacofoundation/cloudsen12/tree/f9490f7de11b4f387f72ef800e73ccbb754711de), revision `f9490f7de11b4f387f72ef800e73ccbb754711de`. The part contains rows from that project's `train` split. SwathPack used none of them for development. We use metadata to form strata, with no cloud labels as codec inputs.

* Take `high` rows dated from 2019-01-01 UTC, with 512 × 512 raster shape and `clear_percentage` in [0, 100]. Visit zones AF, AS, NA, OC, SA in that order. Excluding EU reduces geographic overlap with EuroSAT. This rule does not certify disjoint acquisition footprints.
* Within each zone visit five bins by increasing clear percentage, [0, 20), [20, 40), [40, 60), [60, 80), [80, 100]. Sort each bin by increasing SHA-256 of UTF-8 `SwathPack/transfer/v1/{tortilla:id}`, resolving ties by ID. Take the first two rows with previously unused `roi_id` globally. Fail if any bin runs out.
* Take the central 384 × 384 square from each patch. This excludes the outer margin including any padding on the 509-pixel nominal footprint. Partition it in row-major order into 36 non-overlapping 64 × 64 chips. Retain all 1,800 chips, including constant pixels, clouds, saturation and no-data values. Do no resampling or radiometric scaling.
* Follow the [published band index](https://huggingface.co/datasets/tacofoundation/cloudsen12/blob/f9490f7de11b4f387f72ef800e73ccbb754711de/README.md). Move B8A from zero-based channel 8 to 12 to reproduce EuroSAT order. Store the original sixteen-bit words of each chip in its own uncompressed, little-endian, interleaved TIFF with a common minimal envelope. Count all output bytes. The input here is a **derived TIFF**, with no promise of recovering the original CloudSEN12 container, geotags or margins.

## Comparisons

Use the shipped `full-37`, `filters-37`, `jpegxl-vertical-9`, `trim-jxl`, `lift-jxl` and `ccsds-hybrid-3-early` unchanged. Require byte equality on decompression of every constructed file for every method. Shared assets are present on both ends. Show pooled file bytes and bits per original band sample. For each comparison report the lead saving as one minus the ratio of byte totals, plus counts of smaller, equal and larger results per **patch** (sum over its 36 chips). Break down the same comparison by zone and clear bin. Report the worst and best patch per comparator. Do not pool this study with the EuroSAT test or treat adjacent chips as independent observations.

Source credit goes to Aybar et al., [CloudSEN12+](https://doi.org/10.57760/sciencedb.17702), and Copernicus Sentinel. The [TACO Foundation distribution](https://huggingface.co/datasets/tacofoundation/cloudsen12) at this revision specifies CC0-1.0. Only identifiers, range coordinates, hashes, summary metadata and measurements from this dataset are distributed here.

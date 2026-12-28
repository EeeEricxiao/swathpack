# New locations for a resolution-aware codec

The [first transfer check](../../study/transfer-plan.md) is now development evidence. SwathPack used **2.78×** the bytes of lossless JPEG XL on that set. The next question is whether a predictor trained directly on spectrally grouped, compacted grids can save bytes on unseen CloudSEN12 locations and a later year. The original weights, protocol and negative measurements remain available unchanged.

The first cohort exposed two regularities, exact line repeats shared within spatial resolutions and zero low bits. We inspected its measurements and used some of its chips to try rearrangements. Before selecting any further images we inspected the part index, stratum sizes and feasibility of the separation rule below. No pixel, label mask, compression trial or model quality score on the new panel informs this selection. The source index exposes ranges for transport. Length is never a ranking feature.

## Data boundary

Use only [CloudSEN12 L1C part 0000 at this revision](https://huggingface.co/datasets/tacofoundation/cloudsen12/tree/f9490f7de11b4f387f72ef800e73ccbb754711de). The records come from the source project's training partition. The division here is new and specific to this coding experiment. Use published sample IDs, region, patch size, date and cloud coverage metadata. The codec may use only the pixel values, dimensions and its frozen parameters. Its output must carry any per-image decisions. The original 50 regions of interest and every other capture associated with those identifiers are excluded.

1. Retain `high` patches with shape 512 × 512, a reported clear percentage in [0,100] and an acquisition date in the year specified for the role. Enumerate in **test, validation, train** order. Use zones AF, AS, NA, OC, SA for test, in that order. Only AF, AS and NA are eligible for validation and training.
2. In each zone visit clear percentage bins [0,20), [20,40), [40,60), [60,80), [80,100] in order. Within each bin sort by increasing SHA-256 of the UTF-8 literal `SwathPack/grid/v1/{role}/{tortilla:id}`, breaking ties by sample ID.
3. Reject previously used region IDs, Sentinel tile IDs and angular cells. Define the tile as the final field of the sample ID. Cells use `floor((longitude+180)/3)` and `floor((latitude+90)/2)` in degrees. Also reject any center within **100 km** of a used center, computing Euclidean chord length on a sphere of radius 6,371 km. Apply these checks globally, including all dates for the 50 earlier regions. This is a conservative separation rule on this sphere.
4. Accept the first six eligible **2020** entries per test stratum, three **2019** entries per validation stratum and twenty **2019** entries per train stratum. Any shortage is an error. This gives 150, 45 and 300 locations respectively. Sixty test sites come from zones absent from these training and validation sets. They are a prespecified subgroup.

Use the middle 384 × 384 of each 512 × 512 image with no scaling, cropping it into 36 disjoint 64 × 64 tiles in row-major order. Reorder bands by name to B01…B12 followed by B8A. The principal evaluation unit is a complete **derived TIFF**, with the same fixed 196-byte header as the first transfer study. Recover every derived byte. The source container and margins are excluded. One location is a statistical cluster. Labels in the source package are ignored. Do not drop locations, individual chips or atypical sampling patterns.

Check the manifest in version control before loading development pixels. Fit on training sites only, select on validation and freeze the final comparison before obtaining any test images. Preserve complete timing, size and integrity records. Report results even if the new model loses. This sample balances clear cover and geography and is unsuitable for estimates weighted by global occurrence.

## Source

Aybar et al., [CloudSEN12+](https://doi.org/10.57760/sciencedb.17702), [TACO Foundation distribution](https://huggingface.co/datasets/tacofoundation/cloudsen12) under CC0-1.0. Derived images contain modified Copernicus Sentinel data 2019–2020. See [data credits](../../NOTICE.md). The original images are a separate download.

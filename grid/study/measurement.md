# Evaluation plan before test retrieval

The [split](selection.md) was fixed using metadata. We have seen the new train and validation images, the earlier [failed transfer](../../study/transfer-plan.md) and the protocol results reported below on validation. We have not retrieved any of the new 150 test images at the time of this plan. This is an internal commit-based protocol. It has no independent registration.

## Primary outcome

Compare **full-53**, the joint grid model designated before fitting, against **select**, a paid file-level selector over four JPEG XL control paths. Each of 150 test images provides 36 separate 64 × 64 × 13 uint16 TIFFs with identical 196-byte headers. Run all methods on all 5,400 files. Recover each derived TIFF byte for byte. Publish every result including ties, reversals, unusual sampling patterns and exact duplicate counts. A mismatch, missing location or changed model invalidates the run. Never silently exclude an image or substitute a method.

The metric is **one minus the ratio of total bytes**, positive for fewer bytes with full-53. The denominator is the control's total size. The second rate is eight times the total size divided by the total number of band samples, including repeated samples. Count all file headers, side data, integrity checks, directory entries, entropy payloads, length fields, flags and terminating states that the respective decoder requires. No cross-file compression. Both sides know the profile code. The neural receiver already has the weights in the main comparison. Additionally charge all 94,224 model bytes to the neural side once, with no model cost for the control. Report the first whole number of average-sized files achieving a strict saving and the single-file cost under the same assumption. Code distribution and CPU time are separate.

The lead should show a positive total saving and a positive lower endpoint in the paired interval to support a size improvement on this panel. Report the outcome regardless. A positive result would be **after** adaptation to CloudSEN12. It cannot change the result of the earlier no-refit transfer check.

## What each alternative receives

[Training](training.md) names the three joint seeds. The lead has two gates, an offset and a scale. It uses an SWP1 envelope, the SWN2 model and one complete grid tile. Every native measurement includes a 44-byte directory and integrity structure on top of the TIFF prefix. Literal fallback is allowed. The first codec remains independently decodable.

| Column | Intervention |
| --- | --- |
| full-53, full-89, full-167 | Joint training runs with calibrated histograms |
| spatial-53 | Retrain with no guides or spectral prediction. The masks and shift still apply |
| median-53, spatial-median-53 | Disable each model's entire MLP. Retain the median-edge predictor, causal scale estimate, group offset and recalibrated tables |
| scale-53 | Keep only the uncertainty output |
| location-53 | Keep both gates and the center correction. Replace the learned scale by a fixed group adjustment to the causal estimate |
| no-gates-53 | Disable both gates while keeping the offset and scale |
| no-offset-53 | Disable the additive correction while keeping the gates and scale |
| prior | The lead weights with the analytic prior in place of fitted frequencies |
| eurosat-v1 | The previous 84,332-byte model and unchanged original implementation |

For disabled heads, rerun frequency calibration on the same training rows. Fixed adjustments minimize smoothed in-sample length across integer offsets −32 through 36 in quarter octaves. For each expert use up to 131,072 training events without replacement, seed 40570 plus its index. Disabling outputs changes the predictor after fitting. The spatial fit is a separate retraining intervention. The effect of the MLP is the contrast with **median-53**. The JPEG XL contrast changes the coder as well.

### Lossless JPEG XL

[51 profiles](../research/controls.py) were eligible in the tuning stage, using [two chips per validation location](../research/tune.py). Sort the 36 positions within each site by increasing SHA-256 of UTF-8 `SwathPack/grid/tune/v1/{i}`, where `i` is the zero-based index across validation, and keep the first two. Choose the lowest total byte count in each family, breaking ties by profile name. Every tuning file must round-trip. [Sizes](records/tune.json) and [timing pairs in nanoseconds](records/tune-times-ns.json) cover all 4,590 comparisons.

| Column | Chosen path | JPEG XL effort |
| --- | --- | ---: |
| plain | Vertical stack of 13 original bands | 9 |
| shift | Stack after the common right shift | 9 |
| grid | Three stacks after right shift and exact resolution masks | 9 |
| spectral | Three stacks with the same shift, masks, transmitted Q5 slopes and spectral subtraction as the lead | 7 |
| jxl-v1 | Fixed 16-bit vertical stack from the previous study, reported separately | 9 |
| select | One selector byte plus the smallest entire file from plain, shift, grid or spectral | Varies |

All JPEG XL controls include a four-byte length and the original TIFF prefix. Every chosen stack uses lossless JPEG XL and one thread, at a minimum of nine bits or the unsigned maximum's bit length if greater, except the fixed-precision jxl-v1. The shift control includes one shift byte. The two grouped controls retain the complete appropriate tile metadata plus two 32-bit JPEG XL stream lengths. Spectral subtracts each residual plane's minimum with arithmetic modulo 65,536 and sends thirteen 16-bit rotations for reversal. Grid modes transmit no image-specific advice outside their bytes. Selection resolves exact ties in the order shown. The selected file includes the chosen JPEG XL payload and its required side information, with no additional CRC or random-access directory. The selector can run four encodes per file. Report its sizes without implying equal computational cost.

## Uncertainty and checks

The statistical unit is a **location**, including all 36 files. Use 20,000 paired bootstrap replicates. Within each of the 25 zone and clear-coverage strata, sample six whole sites with replacement. Aggregate the same draws on both sides, then compute the saving for each replicate. Use NumPy PCG64, seed 372020, visit strata in manifest order and use the linear 2.5 and 97.5 percentiles. The implementation stores the digest of the entire index matrix. Validation uses three sites in each of 15 strata and seed 372019.

Prespecified descriptive subgroups are 90 sites in AF, AS and NA, and 60 sites in OC and SA. The latter two zones are absent from the new fits and validation. Use the same stratified design for the two subgroup intervals at the test seed plus one and two, respectively. Show additional descriptive results per zone and clear-cover bin, whole-site win counts, the worst and best files and leave-one-site-out results. No multiplicity correction is applied. Only the full test contrast is primary. The interval conditions on the fit, geography, year, acquisition pipeline and sample balance. Other scenes and new data processing chains may behave differently.

Retain complete size, CRC and timing tables for all 18 methods. Independently decode every joint lead and spatial-53 archive from packed bytes. Compare to the SHA-256 of the original derived file and refit the side information using NumPy integer arithmetic. Report overlaps with training, validation and the original 50-site transfer panel using whole derived TIFF hashes. The two-profile automatic size is the sum of the smaller whole-file result of full-53 and eurosat-v1 per file, choosing the latter on a tie. Report that as a derived figure, with the combined model cost.

## Window check

Use the first whole acquisition in each stratum, 15 validation scenes and 25 test scenes. Convert all 512 × 512 pixels **including the margins** to interleaved little-endian raw samples in the same band order. The compressed source TIFF, geotags and transport bytes are outside this experiment. Test the grid model on a single 64-tile archive per scene. Verify the complete raw raster and compare four square windows to direct source slicing. Use side lengths 32 and 128, each at two offsets. The windows intersect 1, 4, 4 and 9 tiles respectively. Rotate the order over five passes and preserve each latency. Time the one-thread codec in memory with metadata parsing separated from decoding. Include result allocation and checksums. Exclude file I/O, model load and reference comparison. A warm-up tile comes from the first image. These single-worker numbers are distinct from the concurrent size-comparison logs.

## Observed development results

On validation the complete lead uses 23,806,154 bytes against 25,554,059 with select and 25,993,621 with median-53. On the 90 tuning chips, the spectral profile at effort 7 used 1,428,977 bytes, just 45 fewer than effort 9. We keep the selected effort. All three joint fits remain in the final comparison, including seed 167 which used 3,110 fewer validation bytes than the lead. No performance number here is from the new test set.

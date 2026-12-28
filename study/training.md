# First training design

This local record is written after [the membership lock](https://github.com/EeeEricxiao/swathpack/blob/dca730d4d6335527e8c0c48f7e145bc3cf10b011/study/split.json) and before fitting a filter or network on that training population. The [data protocol](protocol.md) covers the three pilot chips. We used synthetic samples to test optimization and serialization. Validation may motivate revisions. Record any revision separately before compressing test images.

## Sampling

The raw input streams contain only the training and validation chips, in ascending manifest ID order. Keep two streams per population, one of unmodified interleaved sample bytes and one of original headers. The first model stage uses no headers. Consecutive identical lines across all bands can be transmitted exactly once, with a separate bit mask for each axis. Sampling happens **after** that compaction.

The [native extractor](../src/research.rs) visits sites in the actual decoding order and uses the encoder's phase decisions. The 64-bit counter state advances once per eligible site via a linear congruential recurrence. Keep a site when the indicated number of leading bits are zero. No gradients or labels enter this rule.

| Output | Eligible sites | Seed | Bits | Expected share |
| --- | --- | ---: | ---: | ---: |
| Filter observations | Training interpolated details | 46273 | 5 | 1/32 |
| Network training and table fitting | All training sites | 13817 | 3 | 1/8 |
| Validation | All validation sites | 24109 | 4 | 1/16 |
| Linear-filter control | Same sites as network training | 13817 | 3 | 1/8 |

Fit one Q14 filter per observed support on training chips only, using constrained least squares and seven reweighting iterations. Each filter sums to one and never reads outside its support. Small or absent supports fall back to the mean of the two immediate anchors, or the one available neighbor. The linear control uses that fallback everywhere.

## Network estimation

The first candidate uses four networks, one for each of the coarse grid, smooth bands, full-resolution bands and interpolated detail. Each takes 48 signed features through two layers of 32 and 16 clipped units. The outputs adjust location in eighths of a count and log deviation in quarter octaves. Train with integrated logistic probabilities plus 0.001 uniform contamination. Probability estimates in this loss are a surrogate. Final size will be measured from actual files.

* Fit seeds 37, 83 and 149. Group g uses seed 4 × seed + g. Seed 37 is the lead model. Repeat it independently on this machine to check the payload and selected states.
* For each network take 1,024 floating updates and 12,288 quantization-aware updates. Each batch draws 8,192 training rows with replacement. AdamW uses weight decay 0.001, gradient norm cap 2 and a cosine schedule after warm-up from 0.003 to 0.00012.
* At the end of warm-up and every 1,024 updates thereafter, evaluate the integer forward pass on a fixed subset of 262,144 validation sites per group, or all sites if smaller. Use NumPy's default generator with seed 820 + g and sample without replacement. Keep the earliest minimum mean surrogate loss among quantization-aware checkpoints. The initial floating phase is ineligible.
* Export symmetric int8 weights and bounded int32 biases. Verify agreement with a separate [integer implementation](../research/layout.py) when restoring each checkpoint. The [deployed runtime](../src/model.rs) requires neither PyTorch nor floating point.

## Frequency calibration and controls

Fit every residual histogram on **training** sites only. Smooth it with 96 samples of analytic mass and allocate 32,768 integer slots, at least one per outcome. Hold the resulting tables fixed at evaluation time. Total training rows include positions that may have contributed to filter fitting. Their count measures work performed and carries no statistical independence claim.

Evaluate the full learned model, its prior-only variant, one retained output head at a time, and a non-neural variant with either the fitted or linear filters. For a disabled location correction use zero. For a disabled scale output optimize a constant group offset on up to 131,072 training sites at quarter-octave resolution, from −32 to 36 inclusive. Recompute the histograms for each ablation. Keep the same format, tile order and byte accounting. These interventions assess a fitted system. They do not retrain the retained heads.

The selection of external controls and the primary file-size contrast will be fixed separately after validation, before test compression.

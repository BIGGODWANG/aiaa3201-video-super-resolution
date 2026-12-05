# Experiment plan

## Required evidence

- Part 1: Bicubic, Lanczos, compact EDSR, and temporal averaging.
- Part 2: a temporally aligned VSR model and a perceptual SR model using official pretrained weights.
- Part 3: adaptive fusion with at least one ablation.
- Quantitative metrics: PSNR, SSIM, LPIPS, FID, and tLPIPS where applicable.
- Qualitative evidence: full frames, identical zoom crops, temporal strips, failure cases, and MP4 outputs.

## Controlled protocol

1. Use the official REDS4 bicubic x4 LR inputs for the primary benchmark; use area-downsampled synthetic LR only for smoke tests.
2. Use the same LR frames for every method.
3. Preserve frame count and output dimensions.
4. Report per-sequence values before macro averages.
5. Keep wild-video results separate from paired benchmark results.
6. Record runtime, peak VRAM, checkpoint hash, and exact command.

For paired evaluation, this repository reports three temporal LPIPS quantities:

- `tlpips_pred`: LPIPS between consecutive predicted frames;
- `tlpips_gt`: the same quantity for ground-truth frames;
- `tlpips_error`: mean absolute deviation between the two temporal-distance sequences.

The direct temporal value measures change but includes true scene motion. The paired error is the primary flicker indicator. FID should be interpreted only on sufficiently large frame sets; a six-frame smoke test is not substantive evidence.

## High-score extension

- Run at least three additional REDS validation sequences.
- Compare stable and perceptual models under both fidelity and perceptual metrics.
- Ablate the maximum fusion weight and each uncertainty term.
- Include a negative result and explain the failure mechanism.


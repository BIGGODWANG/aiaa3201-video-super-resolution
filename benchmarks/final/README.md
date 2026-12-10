# Final experimental evidence

Part 1/2: use six report methods. Original CSVs retain supplemental rows for provenance; the current TecoGAN rows are in part2_tecogan_reds4_raw_v2/ and vimeo_tecogan_raw_v2/, superseding historical TecoGAN rows.
REDS4 main baseline uses 400 targets; Vimeo uses all 7,824 center GT targets. Extra REDS validation is 30 fixed clips x 7 frames = 210 targets, not all 3,000 validation frames.
Part 3 four-method results use their separate FP32 experiments: 28 REDS4 targets and 210 additional targets, same frozen masks. FID is newly computed on all corresponding float outputs with crop4, never decoded MP4 or representative-only PNG.
Reports discuss LPIPS/temporal-distance improvement together with lower PSNR/SSIM and worse FID. No calibrated uncertainty or independent disagreement benefit is established.

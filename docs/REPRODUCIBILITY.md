# Final reproducibility record

Current implementation and data scope are described in README.md and docs/FINAL_SUBMISSION_AUDIT.md. Generated results are in benchmarks/final/; large videos, dense masks, the compact EDSR checkpoint and complete visualization assets are GitHub Release attachments.

- Mandatory Part 2 uses released-pretrained EDVR and TecoGAN. TecoGAN feeds raw recurrent predictions to the next frame and clips only exported images.
- Part 3 uses frozen BasicVSR++/TecoGAN FP32 experts, VGG16 relu3_3 normalized feature disagreement, a fixed D>0.1 selector, and a separate semantic Boolean restriction. No output averaging, router training, threshold retuning or artificial-damage experiments are added to the final experiment.
- REDS4 Part 1/2: 4 videos x 100 targets. Vimeo: 7,824 seven-frame inputs, only center GT. Extra REDS validation: 30 fixed seven-frame clips, 210 targets. Part 3 REDS4 check: only frames14–20, 28 targets; do not confuse it with the 400-frame main baseline.
- RGB metrics crop four HR pixels. PSNR/SSIM, AlexNet LPIPS, adjacent-distance temporal error and 2048D FID are explicitly scoped. Vimeo/Wild prediction-only adjacent LPIPS is not paired temporal error. No registered Wild GT exists.
- Part 3 FID is reconstructed from the same FP32 experts and saved masks; original PSNR/SSIM are checked per scene/method before updating FID on every target. No decoded MP4 or representative-only PNG is substituted.
- Exporters atomically publish each MP4 only after all frames decode; SHA inventories verify exact required method/clip coverage. Playback fps for Vimeo/REDS is an assumption, distinct from source metadata. Wild retains documented orientation, 320x180 inputs and 30fps.
- Fixed seeds, checkpoint/data hashes and input split manifests are preserved. Official pretraining may have used REDS validation scenes. Reported improvements are objective-specific; semantic permission dominates selection and calibrated uncertainty is not established.
- Scoped tests for VGG, Boolean selection and TecoGAN recurrence pass; test and verification records accompany the release. No training/full benchmark is rerun merely to recover context.
- Report uses CVPR LaTeX, eight body pages plus references, all16 assignment references, and the GitHub link at the end of the abstract. AI usage and prompt records are in docs/AI_USAGE.md and docs/AI_PROMPTS.md.

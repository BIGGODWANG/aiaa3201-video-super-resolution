# Final Direction C: pixel-wise hard selection



Frozen BasicVSR++ and TecoGAN receive the same LR sequence. Frozen VGG16 ImageNet relu3_3 features are normalized channel-wise; D=0.5*sum((normalize(fP)-normalize(fG))^2), bilinearly resized to HR and bounded to0–1. The raw selector chooses TecoGAN where D>0.1, otherwise BasicVSR++ (ties stay with fidelity).



The separate semantic system additionally requires frozen SegFormer texture probability>0.5 and excludes detected text/face/person protection. Every RGB pixel is copied exactly from one expert. No continuous output blend, learned router, MC Dropout, temporal smoothing or threshold fitting is implemented in the final tree.



Run scripts/evaluate_vgg_hard_route.py on REDS4 frames14–20 (28 targets/24 pairs), and scripts/evaluate_vgg_hard_reds_val.py on the fixed30 validation clips (210 targets/180 pairs). Both use FP32 experts, crop4 and identical masks/rules. No old experiment cache is required. See README.md for asset acquisition and exact commands. Existing output protocols are protected from accidental overwrite.



Outputs include four-method PSNR/SSIM/LPIPS/temporal-distance metrics, shared0–1 uncertainty maps, Boolean selectors, exact-copy verification and full-decode videos. scripts/complete_part3_fid.py reconstructs the same expert outputs with frozen saved masks and verifies original PSNR/SSIM before computing all-target FID.



On28/210 targets, semantic selection improves mean LPIPS and temporal-distance error, with lower PSNR/SSIM and worse FID. Thresholding retains nearly all semantically eligible pixels, so the current result does not isolate an independent disagreement benefit. The score is not calibrated uncertainty. Official pretraining may have used REDS validation; no unseen-pretraining claim is made.

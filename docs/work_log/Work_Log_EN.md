# Work Log
Video Super-Resolution Project

This log records experiments, results and decisions in the order they were explored. Report editing is excluded. All 45 recoverable experimental figures are included once, with their original files. Chinese text inside the figures is unchanged.

## 01  Review the existing 344-frame held-out evaluation

Existing tests used 344 frames per condition. Switching to BasicVSR++ helped more than fusion itself. Fusion improved LPIPS by about 0.41% on standard inputs, but the evidence was not robust. These were existing results, not a new training run.

## 02  Check protection for text, faces and people

PP-OCRv3 detected text, YuNet detected faces, and SegFormer detected people. Detected regions retained BasicVSR++ output after fusion. Protection depended on successful detection; a wheel detection error showed that the detectors could also fail.

## 03  Choose real-world video material

We chose existing self-recorded, keyboard and plant clips to inspect faces, characters and textures. The earlier night scene was kept as a failure example rather than a main showcase. We avoided deliberately creating severe blur through zooming.

## 04  Reprocess three Wild videos

The three clips contained 998 frames in total. We corrected the keyboard orientation, reprocessed the clips and checked the full videos. Ripples remained in hair and leaves: protection could not repair errors already present in the fidelity backbone.

## 05  Reconsider why fusion gave little benefit

Possible causes were limited expert complementarity, mismatched input degradation, weak gate generalization and overly conservative rules. Both super-resolution experts were frozen pretrained models. Only the small gate was trained.

## 06  Test whether pixel errors can cancel out

Complementarity plots showed that the weaker expert could still help locally. A lower average score alone did not rule out fusion. However, the existence of useful mixtures did not show that a deployable gate could find them.

![Figure 01](figures/01_oracle_development_psnr_complementarity.png)

## 07  Compare fixed BasicVSR and TecoGAN mixtures

On 112 development frames, we compared generative weights of 1 and 0.5, separating useful changes, overshoot and changes in the wrong direction. A fixed 0.5 reduced some overshoot. This was development analysis, not an independent course test.

## 08  Audit the old gate and its gains and losses

Using 56 standard and 56 degraded frames, we tracked selected pixels and their gains and losses. Among selected pixels on standard inputs, about 45.18% improved and 47.94% worsened. We decided to inspect actual outcomes rather than just selected object categories.

![Figure 02](figures/02_gate_audit_heldout56_selection_and_error_budget.png)

## 09  Compare desired and actual selections

We separately visualized opportunities, false selections, missed opportunities and regions blocked by rules. This exposed failures in both the whitelist and the gate. Historical degraded-input plots were retained; those experiments were later paused.

![Figure 03](figures/03_selection_comparison_clean_comparison_zh.png)

![Figure 04](figures/04_selection_comparison_stress_comparison_zh.png)

## 10  Visualize local changes with four metrics

We added local PSNR, SSIM, LPIPS and temporal-error maps. Scattered pixel-error patterns did not rule out larger regions of perceptual benefit. Green area alone could not be treated as net improvement.

![Figure 05](figures/05_local_metric_maps_clean_metrics_zh.png)

![Figure 06](figures/06_local_metric_maps_stress_metrics_zh.png)

## 11  Set aside the old squared-error gate

The old gate was trained mainly on local pixel error but was expected to improve LPIPS and temporal behavior. We decided to reassess selection using those two objectives while still reporting PSNR and SSIM costs.

## 12  Discuss signals without a reference image

We discussed no-reference quality scores combined with motion checks. The first requirement would be to test whether the signal correlated with real gains. This remained a proposal and was not counted as a completed experiment.

## 13  Compare candidate weights with the old gate

With a shared 0–1 scale, we plotted local GT-based LPIPS and temporal candidates alongside the raw and final gate weights. The gate already predicted small weights before the whitelist was applied, so the whitelist could not explain the whole problem.

![Figure 07](figures/07_perceptual_weight_oracles_clean_weights_zh.png)

![Figure 08](figures/08_perceptual_weight_oracles_stress_weights_zh.png)

## 14  Inspect missed and false patch selections

The ship scene had 69 patches with joint improvement opportunities, but only 2 were selected; the city scene had clear false selections. Raising every weight would not solve both failures. The Bus temporal network predicted zero everywhere even though fixed 0.5 helped, revealing poor generalization across scenes.

![Figure 09](figures/09_selection_audit_container_0_clean.png)

![Figure 10](figures/10_selection_audit_city_0_clean.png)

## 15  Train two independent networks and average their weights

We trained separate LPIPS and temporal networks for 1,500 steps each, then took their exact arithmetic mean. Supplementary Akiyo and Bus checks showed some gains, but the models did not consistently beat a spatially shuffled control. We kept the existing system.

![Figure 11](figures/11_unseen_evaluation_bus_clean_weights_zh.png)

## 16  Standardize six methods and four metrics

We displayed the fidelity expert, fixed 0.5, Real-ESRGAN, the LPIPS network, the temporal network and their mean. Reporting PSNR and SSIM did not add them to the training loss. All weight maps used a shared color scale.

![Figure 12](figures/12_six_way_report_all_clean_table.png)

![Figure 13](figures/13_six_way_report_all_stress_table.png)

![Figure 14](figures/14_weights_akiyo_0_clean.png)

![Figure 15](figures/15_weights_bus_0_clean.png)

## 17  Return the main comparison to course REDS4

We evaluated four clips with 14 frames each, totaling 56 frames, for all six methods and four metrics. On standard inputs, the two-network mean still did not consistently beat fixed 0.5. CIF remained supplementary; rankings from different datasets were not mixed.

![Figure 16](figures/16_reds4_six_way56_all_clean_bars.png)

![Figure 17](figures/17_reds4_six_way56_all_stress_bars.png)

![Figure 18](figures/18_weights_000_14_clean.png)

## 18  Pause artificial degradation experiments

After checking the requirements, we confirmed that extra blur, noise and JPEG corruption were optional. We decided to continue with standard inputs only and retain existing degraded-input results as historical records. Their gains would not hide weaknesses on standard inputs.

## 19  Use per-video bars and target/prediction maps

Each video received its own plots with metric frame ranges and reference frames. The top row showed GT candidate targets and their mean; the bottom row showed both predictions and their mean. The mean target was not called a joint optimum.

![Figure 19](figures/19_bars_000_clean.png)

![Figure 20](figures/20_weights_000_clean.png)

![Figure 21](figures/21_bars_011_clean.png)

![Figure 22](figures/22_weights_011_clean.png)

![Figure 23](figures/23_bars_015_clean.png)

![Figure 24](figures/24_weights_015_clean.png)

![Figure 25](figures/25_bars_020_clean.png)

![Figure 26](figures/26_weights_020_clean.png)

## 20  Combine each video’s metrics and weight maps

We combined both sections into one image for easier inspection, using consistent colors and scales. Constant 0, 0.5 and 1 maps no longer occupied the weight-map panels. These visualizations were kept as intermediate results.

![Figure 27](figures/27_combined_000_clean_combined.png)

![Figure 28](figures/28_combined_011_clean_combined.png)

![Figure 29](figures/29_combined_015_clean_combined.png)

![Figure 30](figures/30_combined_020_clean_combined.png)

## 21  Try dense REDS routing and inspect training targets

We used 24 training videos, 6 validation videos and seven-frame clips, with mixture candidates from 0 to 1 in steps of 0.1. The first version learned gains for 11 candidates and selected a ratio. PixelShuffle produced a grid pattern; checking raw arrays confirmed a prediction artifact rather than a plotting error.

![Figure 31](figures/31_training_samples_001_crop0_targets.png)

![Figure 32](figures/32_training_samples_009_crop0_targets.png)

## 22  Regress reference weights directly

We removed the grid-style output and used two independent small U-Nets to regress GT reference weights. After a single-sample fitting check, each network trained for 1,600 steps. On 28 REDS4 frames, the LPIPS network scored 0.143957 versus 0.156213 for BasicVSR++. The temporal network and their mean were not consistently successful.

![Figure 33](figures/33_reds4_check28_000_combined.png)

![Figure 34](figures/34_reds4_check28_011_combined.png)

![Figure 35](figures/35_reds4_check28_015_combined.png)

![Figure 36](figures/36_reds4_check28_020_combined.png)

## 23  Emphasize high weights and diagnose constant predictions

To address pale predictions and missed sky regions, we tried stronger penalties for high targets, gradient/boundary constraints and temporal context, and checked constant-solution behavior. Several factors changed together, so no single change could explain the outcome. The temporal network was later paused.

## 24  Try within-image high/low-weight contrast supervision

Version 3 first fitted four crops, then trained on the full set, also changing gradient accumulation and checkpoint selection. Contrast improved, but locations remained wrong. LPIPS on 28 frames was 0.153358, worse than the original direct model’s 0.143957, so it did not replace the baseline.

![Figure 37](figures/37_reds4_check28_000_lpips_before_after.png)

![Figure 38](figures/38_reds4_check28_000_combined.png)

![Figure 39](figures/39_reds4_check28_011_combined.png)

![Figure 40](figures/40_reds4_check28_015_combined.png)

![Figure 41](figures/41_reds4_check28_020_combined.png)

## 25  Return to one-factor comparisons

The review found simultaneous changes to loss, learning rate, gradient accumulation, prefitting and checkpoint selection, making causes hard to interpret. We chose the original direct-supervision model as the baseline and decided to change one factor at a time.

## 26  Increase the penalty only for high reference weights

We changed only SmoothL1 weighting to normalized (1 + 2 × reference weight), keeping architecture, seed, order, learning rate and the 1,600-step budget. Validation LPIPS improved from 0.16168 to 0.15563, but REDS4 worsened from 0.14396 to 0.15068. Weights rose overall and false selections increased, so we retained the original.

![Figure 42](figures/42_reds4_check28_000_review.png)

![Figure 43](figures/43_reds4_check28_011_review.png)

![Figure 44](figures/44_reds4_check28_015_review.png)

![Figure 45](figures/45_reds4_check28_020_review.png)

## 27  Pause further training and review the targets

We decided to check target stability and discrimination before adding more training. Local LPIPS uses overlapping neighborhoods, so assembling individually optimal weights does not guarantee the best whole-image result.

## 28  Keep the opportunity shown by the original visualizations

The maps still showed coherent green regions, supporting local complementarity. The current failure was finding those regions without GT. We retained the comparison figures and failure records; darker maps or sharper images alone were not evidence of improvement.

## 29  Check Real-ESRGAN implementation and task suitability

With identical weights, our full-frame output exactly matched the official RRDB implementation on five checked inputs. Full-frame processing changed LPIPS only slightly relative to tiling and did not reverse the ranking. Expert mismatch with clean bicubic inputs was a stronger suspect than an implementation error.

## 30  Refocus on the two required course models

We reconfirmed that Part 2 required EDVR and TecoGAN, while training or fine-tuning was optional. We paused new Real-ESRGAN fusion training and prioritized TecoGAN’s recurrent feedback and required inference coverage. Later completion work was not counted as training completed in this phase.

## Sources and retained images

Compiled from the project’s main and branch chats, PROJECT_STATUS and locally archived training records. Two temporary pasted screenshots were unavailable and were not recreated; the related experiment figures are retained among the 45 images. Source paths and checksums are listed in figure_index.json. This log is stored locally and is separate from the final GitHub code.
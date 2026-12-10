# AIAA3201 Project 1: Video Super-Resolution

Final study: Part 1 bicubic/Lanczos, aligned temporal averaging and compact EDSR; Part 2 released-pretrained EDVR and TecoGAN; Part 3 Direction C frozen BasicVSR++/TecoGAN pixel-wise hard selection with VGG disagreement and semantic permission. Each selected RGB pixel is copied from one expert; the final method has no linear output blending or router training.

Repository: https://github.com/BIGGODWANG/aiaa3201-video-super-resolution

## Final materials and actual scope

[Final release and all downloads](https://github.com/BIGGODWANG/aiaa3201-video-super-resolution/releases/tag/final-2026-12-10)

The release splits all 46,944 mandatory Vimeo output videos into six method archives (7,824 clips each); it also contains all six-method REDS4/Wild videos, Part 3 evidence, dense masks, the compact model and report sources. SHA256SUMS.txt and coverage inventories accompany the downloads. The source repository stores the code and [final measurements](benchmarks/final/); large artifacts are Release attachments.

![Hard-selection pipeline](assets/pipeline.png)

[REDS4 evidence preview](assets/reds4_000_evidence.png) · [Additional REDS water scene](assets/reds_val_010_evidence.png)


- report/final/Report_EN.pdf: CVPR report, 8 body pages + 1 references page.
- report/final/Report_ZH.pdf and Visual_Evidence_ZH.pdf: supplementary reading copies.
- docs/FINAL_SUBMISSION_AUDIT.md: requirement-by-requirement verification.
- results/visuals_part3_v1/: all 34 scene evidence sheets, editable pipeline and 10 synchronized videos.

Part 1/2 evaluation covers all 400 REDS4 targets, 7,824 Vimeo center targets, and 30 extra REDS validation clips of 7 frames each (210 targets, not the full 3,000 frames). Corrected TecoGAN raw-feedback metrics are in results/vimeo_tecogan_raw_v2/ and results/part2_tecogan_reds4_raw_v2/. Three real recordings have no registered GT. Vimeo has only center GT: adjacent prediction LPIPS is not paired temporal error.

Part 3 four-system evaluation covers 28 REDS4 targets and 210 additional targets in separate results/vgg_hard_route_v2/ and results/vgg_hard_reds_val_v2/. Semantic hard selection improves LPIPS and temporal-distance error while reducing PSNR/SSIM. Most selection is driven by semantic permission; disagreement is not calibrated uncertainty and its independent benefit is not established. MC Dropout was not evaluated. Historical Real-ESRGAN fusion and artificial-damage experiments are archived, not the final report method.

## Environment

Use Python 3.11+ (new provenance scripts use hashlib.file_digest), compatible PyTorch/torchvision, and CUDA for practical inference. Install a matching torchvision build if your PyTorch installation does not include it.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -e .
```

See checkpoints/README.md, data/README.md and THIRD_PARTY.md for licensed model/data sources and hashes. Datasets, downloaded weights, environments and caches are not committed to GitHub.

## Part 1 and Part 2

```powershell
.venv\Scripts\python.exe scripts/download_models.py all
.venv\Scripts\python.exe scripts/run_part1.py --input data/REDS4/sharp_bicubic/000 --edsr-checkpoint checkpoints/compact_edsr_x4.pt --output results/part1_new/000
.venv\Scripts\python.exe scripts/run_benchmark.py --gt-root data/REDS4/GT --lr-root data/REDS4/sharp_bicubic --output results/reds4_new --device cuda --batch-size 2 --fps 24 --compute-fid
.venv\Scripts\python.exe scripts/run_vimeo_benchmark.py --output results/vimeo_new --compute-fid --device cuda
.venv\Scripts\python.exe scripts/run_vimeo_tecogan_raw_v2.py --output results/vimeo_tecogan_new --compute-fid --device cuda
```

The generic benchmark includes historical supplemental methods; the final Part 1/2 report uses only its six stated methods. The default Vimeo exporter saves 8 demonstrations; use --demo-count 7824 for a future run that must export every clip. The final Release exports every clip separately through scripts/export_required_videos.py and scripts/export_neural_videos_method.py; the original benchmark default still saves only eight demonstrations. The official TecoGAN TensorFlow weights require the conversion procedure in checkpoints/README.md. Compact EDSR training is documented in scripts/train_compact_edsr.py and data/README.md; it is a small independent-frame model, not the full original EDSR.

## Part 3 hard selection

```powershell
.venv\Scripts\python.exe scripts/download_part3_assets.py
.venv\Scripts\python.exe scripts/prepare_vgg_disagreement.py
.venv\Scripts\python.exe scripts/evaluate_vgg_disagreement.py
.venv\Scripts\python.exe scripts/evaluate_vgg_hard_route.py
.venv\Scripts\python.exe scripts/prepare_reds_val_part12.py
.venv\Scripts\python.exe scripts/evaluate_vgg_hard_reds_val.py
.venv\Scripts\python.exe scripts/make_part3_visuals.py
```

The evaluation scripts use fixed repository-relative inputs and output directories, reject existing protocol files to preserve results, and require the data/checkpoints documented in docs/VGG_HARD_ROUTE_V2.md. For reruns, use a fresh checkout/result directory or change the output constant deliberately; do not overwrite published evidence. The extra REDS validation manifest fixes the clip starts. scripts/complete_part3_fid.py adds same-protocol FID from reconstructed FP32 arrays after checking original PSNR/SSIM; it uses the saved masks, not a new router. The REDS4 script requires the earlier v1 disagreement cache for its diagnostic comparison (generated by evaluate_vgg_disagreement.py above); see its explicit controls before reproducing that comparison.

```powershell
.venv\Scripts\python.exe -m pytest -q tests/test_vgg_disagreement.py tests/test_vgg_hard_route.py
```

## Report and release

See report/README.md for LaTeX sources/build instructions. The latest English layout places metrics at the bottom of page 7 and starts Section 8 on page 8. Follow docs/FINAL_SUBMISSION_AUDIT.md before uploading. Canvas receives the English report only; all code, result evidence and processed videos are on GitHub and its final Release. Third-party datasets and downloaded pretrained weights use their original cited sources.

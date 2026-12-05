# AIAA3201 Project 1 — Video Super-Resolution

Reproducible x4 video super-resolution study covering all three required parts:

1. interpolation, motion-aligned averaging, and compact EDSR;
2. official-pretrained EDVR, BasicVSR, Real-ESRGAN, and TecoGAN;
3. adaptive stable/perceptual fusion with weight, component, oracle, and expert-replacement ablations.

The evaluation reports RGB PSNR/SSIM, LPIPS, paired temporal-LPIPS error, FID, runtime, and peak memory.

## Completed Vimeo evaluation

The teacher-provided Vimeo test set was evaluated on all 7,824 seven-frame
clips with nine methods. Only `target/im4.png` has HR ground truth: PSNR,
SSIM, LPIPS and FID use the center frame. Prediction-only temporal LPIPS
is reported separately; paired temporal error is unavailable on this set.

Place the course archive at `data/vimeo_super_resolution_test.zip`, then run:

```powershell
.venv\Scripts\python.exe scripts\run_vimeo_benchmark.py --output results\vimeo_full --compute-fid --device cuda
```

The runner reads the ZIP directly, saves eight representative clips, and
checkpoints every 100 clips. Add `--resume` to recover the last checkpoint.
Use a new output directory for a new run; `--limit 100` selects a fixed subset.

Full-set summaries are in `benchmarks/`. BasicVSR achieves 34.488 dB PSNR,
0.1052 LPIPS and 10.043 FID; adaptive fusion achieves 34.485 dB, 0.1059 and
10.227. TecoGAN has the lowest FID (8.985), but lower fidelity (24.510 dB).
Fusion does not improve the overall results. Runtime and memory from this
shared-process run include interruptions and resident metric/model allocations;
they should not be treated as isolated model efficiency measurements.

Datasets, weights, caches and presentation/video build artifacts are excluded
from the public repository. A team-recorded wild clip remains to be evaluated.

## Environment

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -e .
.venv\Scripts\python.exe -m pytest -q
```

## Checkpoints

```powershell
.venv\Scripts\python.exe scripts\download_models.py all
```

Expected files:

- `checkpoints/edvrm_x4_8x4_600k_reds_20210625-e29b71b5.pth`
- `checkpoints/basicvsr_reds4_20120409-0e599677.pth`
- `checkpoints/RealESRGAN_x4plus.pth`
- `checkpoints/TecoGAN_official_x4.pth`

The official TecoGAN release is a TensorFlow 1.x checkpoint. Convert it once;
normal inference then uses only PyTorch:

```powershell
.venv\Scripts\python.exe -m pip install tensorflow-cpu==2.20.0
Expand-Archive checkpoints\TecoGAN_model.zip tmp\tecogan_official -Force
.venv\Scripts\python.exe scripts\convert_tecogan_checkpoint.py `
  --checkpoint-prefix tmp\tecogan_official\TecoGAN `
  --output checkpoints\TecoGAN_official_x4.pth
```

URLs, hashes, licenses, and provenance are in [checkpoints/README.md](checkpoints/README.md) and [THIRD_PARTY.md](THIRD_PARTY.md).

## Primary benchmark

The paired benchmark is official REDS4: sequences `000`, `011`, `015`, and `020`, each with 100 HR/LR pairs. See [data/README.md](data/README.md) for source and layout.

```powershell
.venv\Scripts\python.exe scripts\run_benchmark.py `
  --gt-root data\REDS4\GT `
  --lr-root data\REDS4\sharp_bicubic `
  --output results\reds4_full `
  --device cuda --batch-size 2 --fps 24
```

The runner loads each neural model once, bounds host memory per sequence, and produces aggregate/per-sequence CSV files, PNG frames, MP4 previews, an environment manifest, runtime, and VRAM measurements. Add `--compute-fid` for a bounded post-pass. `--max-frames N --no-videos` is for smoke tests only.

## Part 1: compact model

Train on an independent sequence rather than REDS4 test frames:

```powershell
.venv\Scripts\python.exe scripts\train_compact_edsr.py `
  --train-dir data\night_flight-640-jpg `
  --scale 4 --epochs 20 --steps-per-epoch 100 `
  --output checkpoints\compact_edsr_x4.pt
```

Evaluate interpolation, aligned averaging, and the compact model:

```powershell
.venv\Scripts\python.exe scripts\run_part1.py `
  --input data\REDS4\GT\000 --input-is-hr --scale 4 `
  --edsr-checkpoint checkpoints\compact_edsr_x4.pt `
  --output results\part1\000
```

Evaluate the trained compact model on all official REDS4 LR/GT pairs and merge
its row into the formal benchmark tables:

```powershell
.venv\Scripts\python.exe scripts\evaluate_compact_edsr.py `
  --benchmark results\reds4_full `
  --checkpoint checkpoints\compact_edsr_x4.pt `
  --device cuda --batch-size 2
```

## Part 2: individual runners

```powershell
.venv\Scripts\python.exe scripts\run_part2_edvr.py `
  --input data\REDS4\sharp_bicubic\000 --gt data\REDS4\GT\000 `
  --output results\part2\edvr_000

.venv\Scripts\python.exe scripts\run_part2_basicvsr.py `
  --input data\REDS4\sharp_bicubic\000 --gt data\REDS4\GT\000 `
  --checkpoint checkpoints\basicvsr_reds4_20120409-0e599677.pth `
  --output results\part2\basicvsr_000

.venv\Scripts\python.exe scripts\run_part2_realesrgan.py `
  --input data\REDS4\sharp_bicubic\000 --gt data\REDS4\GT\000 `
  --checkpoint checkpoints\RealESRGAN_x4plus.pth `
  --output results\part2\realesrgan_000

.venv\Scripts\python.exe scripts\run_part2_tecogan.py `
  --input data\REDS4\sharp_bicubic\000 `
  --ground-truth data\REDS4\GT\000 `
  --checkpoint checkpoints\TecoGAN_official_x4.pth `
  --output results\part2\tecogan_000
```

Run the video-aware expert over the already materialized 400-frame benchmark:

```powershell
.venv\Scripts\python.exe scripts\evaluate_edvr.py `
  --benchmark results\reds4_full --device cuda

.venv\Scripts\python.exe scripts\run_tecogan_benchmark.py `
  --benchmark results\reds4_full `
  --checkpoint checkpoints\TecoGAN_official_x4.pth `
  --output results\tecogan_benchmark --device cuda
```

## Part 3: adaptive fusion ablation

```powershell
.venv\Scripts\python.exe scripts\run_ablation_benchmark.py `
  --benchmark results\reds4_full `
  --output results\ablation_full --device cuda --batch-size 2
```

The ablation scans five blend weights, uniform blending, and removal of texture,
disagreement, and temporal terms over all four REDS4 sequences.

The follow-up replaces Real-ESRGAN with TecoGAN and tests direct, adaptive, and
frequency-separated fusion:

```powershell
.venv\Scripts\python.exe scripts\run_advanced_fusion_analysis.py `
  --benchmark results\reds4_full --perceptual-method tecogan `
  --output results\fusion_advanced_tecogan
.venv\Scripts\python.exe scripts\run_tecogan_fusion_grid.py `
  --benchmark results\reds4_full --output results\tecogan_fusion_grid --device cuda
```

On REDS4, TecoGAN improves markedly over Real-ESRGAN in LPIPS and FID, but does
not beat BasicVSR: 22.028 dB PSNR, 0.1844 LPIPS, 0.0095 temporal-LPIPS error,
and 14.09 FID. Only 0.20% of pixels favor it under the local gradient oracle.
The best low-weight fusion changes metrics by less than 0.1%, so the checked
conclusion is degradation mismatch and insufficient expert complementarity,
not a claimed fusion gain.

## Degradation-shift study

The same 400 REDS4 targets were also evaluated with the supplied
`blur_bicubic` inputs. EDVR drops from 30.402 to 24.646 dB and BasicVSR from
31.263 to 24.759 dB, while TecoGAN remains inaccurate at 21.802 dB. This
matched-input study supports degradation mismatch as the main failure source.
The complete outputs are in `results/reds4_blur`; TecoGAN's aggregate metrics
are in `results/tecogan_blur`.

## Wild-video proxy

The checked experiment uses the first 48 frames of Xiph's public Bus sequence
as a reproducible unpaired proxy. Replace this input with a team-recorded clip
before submission to satisfy the brief literally.

```powershell
.venv\Scripts\python.exe scripts\run_wild.py `
  --input data\wild\bus_frames --output results\wild_bus `
  --device cuda --fps 30
```

## Figures and report

```powershell
.venv\Scripts\python.exe scripts\make_figures.py `
  --benchmark results\reds4_full --sequence 000 --frame 50 `
  --ablation results\ablation_full\ablation.csv `
  --output results\figures

.venv\Scripts\python.exe scripts\export_report_tables.py `
  --metrics results\reds4_full\metrics_aggregate.csv `
  --ablation results\ablation_full\ablation.csv `
  --output report\generated
```

Compile `report/main.tex` with the included official CVPR style after replacing the author placeholders.

Checked deliverables are written to:

- `report/main.pdf` — six-page CVPR-style report;
- `presentation/output/VSR_Project_1_Presentation_Original_Style_v3.pptx` —
  eight-slide, four-minute deck with full speaker notes and native PowerPoint
  charts;
- `presentation/SPEAKER_SCRIPT.md` — standalone rehearsal copy of the complete
  English narration.

The report identifies Zhirui CAI, Group 5, but still contains a public-GitHub
placeholder. The public Bus clip is a reproducible proxy; add a team-recorded
clip before submission.

## Protocol

- Official bicubic x4 REDS4 PNG inputs, sorted by filename.
- RGB PSNR/SSIM on `[0,1]` values with a four-pixel HR border crop.
- AlexNet LPIPS and paired `tlpips_error`, which compares predicted versus reference adjacent-frame change.
- Dataset-level FID is supporting evidence only because video frames are correlated.
- Wild video is reported separately without PSNR/SSIM unless genuine HR exists.

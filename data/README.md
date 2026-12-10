# Data

## Vimeo super-resolution test archive

- Local: `data/vimeo_super_resolution_test.zip` (7,195,379,410 bytes).
- Source dataset: Vimeo-90K; seven LR frames and center-frame-only HR targets.
- SHA-256: `0047b492b330b1fb3cb60565a14d05007364781b9f5284f2938396129e8c5f15`.
- All ZIP members pass CRC; all 7,824 listed clips have seven LR frames and one center GT frame.
- `low_resolution/`: 64x112 LR; `input/`: bicubic-upscaled inputs; `target/`: 256x448 GT **im4.png only**.
- Use the supplied LR directly; evaluate center-frame PSNR/SSIM/LPIPS. Paired temporal error cannot be evaluated without consecutive GT frames.
- Stream from the archive to save disk space. Example subset validation:

```powershell
.venv\Scripts\python.exe scripts\run_vimeo_benchmark.py --output results\vimeo_subset100 --limit 100 --demo-count 8 --device cuda
```

Omit `--limit` for the full test list; use a new output directory. `--compute-fid` enables dataset-level FID on center frames. Demo playback uses an assumed 24 fps, since source fps is not supplied. Subset outputs are not full-test-set results. Archive readme restricts usage to non-commercial work; cite Xue et al., Video Enhancement with Task-Oriented Flow.

Datasets are not committed. The completed local layout is:

```text
data/
  REDS4/
    GT/{000,011,015,020}/
    sharp_bicubic/{000,011,015,020}/
  night_flight-640-jpg/
  wild/<sequence>/
```

## REDS4 benchmark

- Source: VRT official release, `testset_REDS4.tar.gz`
- URL: https://github.com/JingyunLiang/VRT/releases/download/v0.0/testset_REDS4.tar.gz
- SHA-256: `8b77b5d77b7fca4237e1cdb2f157dabdf833cd6b3627e7b43034cf803b3b337c`
- Contents: four 100-frame sequences, HR 1280x720 and bicubic x4 LR 320x180
- Underlying dataset: REDS, released under CC BY 4.0
- REDS page: https://seungjunnah.github.io/Datasets/reds.html

## Compact-EDSR training sequence

- Source: Xiph.org Test Media, Night Flight
- URL: https://media.xiph.org/video/misc/night_flight-640-jpg.tar.gz
- SHA-256: `1a30822c14d4d0bb89def708027a30639a84ec21f247d01f817804c67dddfa29`
- Contents: 214 JPEG frames at 640x480
- The Xiph page marks this sequence "no commercial use"; it is used only for non-commercial coursework.
- Page: https://media.xiph.org/video/misc/

## Wild video

Put an original handheld clip under `data/wild/` and extract ordered frames with `scripts/extract_video.py`. Do not report paired fidelity metrics for wild clips without ground truth.

Six team-recorded night-time phone MP4s were provided locally on 2026-12-07.
`scripts/run_phone_evaluation.py` processes them without replacing the originals;
source filenames, sizes, FPS and SHA-256 values are recorded in result manifests.
See `docs/PHONE_EVALUATION.md` for the source mapping and explicit pre-resizing
protocol. These recordings and generated videos are excluded from the repository.

A reproducible public proxy is also included locally for pipeline verification:

- Source: Xiph.org Derf collection, `bus_cif.y4m`
- URL: https://media.xiph.org/video/derf/y4m/bus_cif.y4m
- Local artifact: the first 8,019,968 bytes of the stream, SHA-256
  `a8e770767b0f086c3816e2e4d2af2adbd76cc455a7904ae5471c8ac01277d2d3`
- Decoded subset: the first 48 complete frames under `data/wild/bus_frames/`
- Purpose: reproducible unpaired smoke/qualitative evaluation only; it does not
  replace the project requirement for a team-recorded phone/webcam clip.


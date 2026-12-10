# Complete uncertainty-aware fusion

Current validation (2026-12-08): frozen v2 has 344 reserved frames per
condition, using original 56 + new 288, with 12 figure pairs and a six-page
Chinese evidence pack. See `HELDOUT344.md` for current results and commands.
The 56-frame screening commands/results below are historical and must not
replace the new table. No full-400-frame or full-Vimeo v2 result is claimed.


The implementation uses the released REDS4 BasicVSR++ weights as the stable
expert, Real-ESRGAN as the perceptual expert, SegFormer-B0/ADE20K to identify
vegetation/water textures, PP-OCRv3 to detect text, and YuNet to detect faces.
Person pixels are also protected conservatively. This replaces the previous
hand-crafted texture-only gate, while preserving the original system for comparison.

The learned four-output pixel MLP predicts two local reconstruction risks,
the probability that the perceptual expert has lower local MSE, and a blend
coefficient. Targets are 7x7 local RGB errors, available only during training.
Temperature scaling is fitted on a separate calibration block. This probability
has a specific measurable event; it is not a universal confidence score.

Training uses only Xiph Night Flight, frames 0–97 in seven-frame clips;
calibration uses frames 140–181. Frame blocks are separated but share one video,
so broad calibration cannot be claimed. The released benchmark GT is never passed
into deployed fusion. Clean and seeded blur/noise/JPEG variants train the gate.
The test stress configuration is fixed in the protocol before evaluation.

The first Night Flight-only model was a development iteration, not a final result:
it was overconfident on REDS4 development frames 0–13. The second iteration adds
independent Vid4 calendar/foliage/walk training crops and city calibration crops,
with a small Night Flight sample. Vid4 is therefore **development data**, not an
evaluation benchmark for this system. Platt scaling fits both logit scale and bias
on the independent calibration scenes. REDS4 frames 14–27 of each sequence are
reserved for the next held-out check; no parameters are selected on those results.
Neither iteration is assumed to be perfectly calibrated under distribution shift.

Only semantic texture regions with confident labels are eligible for transfer.
The beneficial-expert probability suppresses risky transfers. Weights are
motion-warped from the previous frame and smoothed using photometric reliability.
Protected text/face/person masks are applied **after** all smoothing, giving exact
equality to BasicVSR++ within detected protected pixels. Detection itself can fail.

## Reproduce

Install `requirements.txt` and obtain the pretrained assets listed in
`THIRD_PARTY.md` (weights are excluded from Git).

```powershell
.venv\Scripts\python.exe scripts\download_part3_assets.py
.venv\Scripts\python.exe scripts\train_risk_gate.py
.venv\Scripts\python.exe scripts\train_risk_gate_diverse.py
.venv\Scripts\python.exe scripts\evaluate_complete_fusion.py --output results\part3_complete\reds4_heldout_v2 --start-frame 14 --frames-per-sequence 14 --gate-checkpoint checkpoints\calibrated_risk_gate_v2.pt
.venv\Scripts\python.exe -m pytest -q tests\test_complete_fusion.py
```

If canonical Hugging Face connections reset, `--hf-mirror` retrieves the same
assets and still checks fixed SHA-256 values. Vid4 development data comes from
`https://github.com/JingyunLiang/VRT/releases/download/v0.0/testset_Vid4.tar.gz`;
save it as `data/testset_Vid4_gate_development.tar.gz`. Night Flight uses the
archive already documented in `data/README.md`. No full extraction is needed.

The held-out 14-frame run scores frames 14–27 of each REDS4 sequence,
56 frames per condition, with native x4 paired LR/GT and a four-HR-pixel crop.
It is a screening experiment, not the full 400-frame REDS4 benchmark. Pass
`--frames-per-sequence 100 --output results/part3_complete/reds4_full` for full
coverage. Inference uses seven-frame chunks and resets recurrent context per
chunk; temporal metrics exclude pairs across those resets.

Compare BasicVSR++ against BasicVSR to measure the backbone upgrade. Compare
the full system against **BasicVSR++ alone** to measure the actual fusion benefit.
Clean and stress conditions must be reported separately. The stress inputs are
synthetic and must not be presented as original captured wild video. Ablations
include the old hybrid, uniform mixing, no semantic protection and no temporal
weight smoothing. Calibration metrics on the fitted calibration block are not
held-out test results. Test Brier/ECE are recorded separately.

Detailed rows, masks, probabilities, predicted risks, videos and completion state
are saved under `results/part3_complete/`. Do not claim success from a run still
in progress or from a favorable example alone.

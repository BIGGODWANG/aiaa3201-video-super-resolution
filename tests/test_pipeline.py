from __future__ import annotations

import numpy as np

from vsr_project.baselines import bicubic, lanczos, temporal_average
from vsr_project.degradation import synthetic_lr
from vsr_project.fusion import adaptive_fusion
from vsr_project.metrics import crop_border, evaluate_sequence, psnr, rgb_to_y, ssim


def sample_frames() -> np.ndarray:
    y, x = np.mgrid[0:24, 0:32]
    base = np.stack(
        [x / 31.0, y / 23.0, (x + y) / 54.0], axis=2
    ).astype(np.float32)
    return np.stack([base, np.roll(base, 1, axis=1), np.roll(base, 2, axis=1)])


def test_degradation_and_baseline_shapes() -> None:
    lr, gt = synthetic_lr(sample_frames(), 2)
    assert lr.shape == (3, 12, 16, 3)
    assert gt.shape == (3, 24, 32, 3)
    assert bicubic(lr, 2).shape == gt.shape
    assert lanczos(lr, 2).shape == gt.shape
    assert temporal_average(lr, 2).shape == gt.shape


def test_metrics_identical_images() -> None:
    image = sample_frames()[0]
    assert np.isinf(psnr(image, image))
    assert abs(ssim(image, image) - 1.0) < 1e-9


def test_metric_protocol_options() -> None:
    frames = sample_frames()
    assert crop_border(frames, 2).shape == (3, 20, 28, 3)
    assert rgb_to_y(frames).shape == (3, 24, 32, 1)
    values = evaluate_sequence(frames, frames, crop=2, color_space="y")
    assert np.isinf(values["psnr"])
    assert abs(values["ssim"] - 1.0) < 1e-9


def test_adaptive_fusion_is_bounded() -> None:
    stable = sample_frames()
    perceptual = np.clip(stable * 1.05, 0.0, 1.0)
    fused, masks = adaptive_fusion(stable, perceptual, max_weight=0.4)
    assert fused.shape == stable.shape
    assert masks.shape == stable.shape[:3]
    assert float(masks.min()) >= 0.0
    assert float(masks.max()) <= 0.4 + 1e-6
    assert float(fused.min()) >= 0.0
    assert float(fused.max()) <= 1.0


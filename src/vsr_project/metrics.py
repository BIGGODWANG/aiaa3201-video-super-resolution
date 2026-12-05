from __future__ import annotations

import math

import cv2
import numpy as np


def _validate_pair(prediction: np.ndarray, target: np.ndarray) -> None:
    if prediction.shape != target.shape:
        raise ValueError(f"Shape mismatch: {prediction.shape} != {target.shape}")
    if prediction.ndim != 3 or prediction.shape[-1] != 3:
        raise ValueError("Expected an RGB image with shape HxWx3")


def crop_border(frames: np.ndarray, border: int) -> np.ndarray:
    """Remove an equal spatial border from an image or T-H-W-C sequence."""
    if border < 0:
        raise ValueError("border must be non-negative")
    if border == 0:
        return frames
    if frames.ndim not in (3, 4) or frames.shape[-1] != 3:
        raise ValueError("Expected HxWx3 or TxHxWx3 RGB data")
    height, width = frames.shape[-3:-1]
    if 2 * border >= height or 2 * border >= width:
        raise ValueError(
            f"border {border} is too large for spatial size {height}x{width}"
        )
    return frames[..., border:-border, border:-border, :]


def rgb_to_y(frames: np.ndarray) -> np.ndarray:
    """Convert normalized RGB data to BT.601 digital luma in [0, 1]."""
    if frames.shape[-1] != 3:
        raise ValueError("Expected RGB data with three channels")
    # MATLAB/BasicSR-compatible limited-range Y conversion, normalized to [0, 1].
    return (
        16.0 / 255.0
        + frames[..., 0] * (65.481 / 255.0)
        + frames[..., 1] * (128.553 / 255.0)
        + frames[..., 2] * (24.966 / 255.0)
    )[..., None]


def psnr(prediction: np.ndarray, target: np.ndarray) -> float:
    _validate_pair(prediction, target)
    mse = float(np.mean((prediction.astype(np.float64) - target.astype(np.float64)) ** 2))
    if mse == 0.0:
        return math.inf
    return 10.0 * math.log10(1.0 / mse)


def ssim(prediction: np.ndarray, target: np.ndarray) -> float:
    _validate_pair(prediction, target)
    x = prediction.astype(np.float64)
    y = target.astype(np.float64)
    height, width = x.shape[:2]
    kernel = min(11, height if height % 2 else height - 1, width if width % 2 else width - 1)
    kernel = max(3, kernel)
    sigma = 1.5 if kernel >= 7 else 0.8
    c1 = 0.01**2
    c2 = 0.03**2
    values: list[float] = []
    for channel in range(3):
        xc = x[..., channel]
        yc = y[..., channel]
        mu_x = cv2.GaussianBlur(xc, (kernel, kernel), sigma)
        mu_y = cv2.GaussianBlur(yc, (kernel, kernel), sigma)
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y
        sigma_x2 = cv2.GaussianBlur(xc * xc, (kernel, kernel), sigma) - mu_x2
        sigma_y2 = cv2.GaussianBlur(yc * yc, (kernel, kernel), sigma) - mu_y2
        sigma_xy = cv2.GaussianBlur(xc * yc, (kernel, kernel), sigma) - mu_xy
        numerator = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
        denominator = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
        values.append(float(np.mean(numerator / np.maximum(denominator, 1e-12))))
    return float(np.mean(values))


def evaluate_sequence(
    prediction: np.ndarray,
    target: np.ndarray,
    crop: int = 0,
    color_space: str = "rgb",
) -> dict[str, float]:
    if prediction.shape != target.shape:
        raise ValueError(f"Sequence shape mismatch: {prediction.shape} != {target.shape}")
    prediction = crop_border(prediction, crop)
    target = crop_border(target, crop)
    if color_space not in {"rgb", "y"}:
        raise ValueError("color_space must be 'rgb' or 'y'")
    if color_space == "y":
        prediction_y = rgb_to_y(prediction)
        target_y = rgb_to_y(target)
        # Repeating luma preserves the existing, well-tested SSIM implementation.
        prediction = np.repeat(prediction_y, 3, axis=-1)
        target = np.repeat(target_y, 3, axis=-1)
    psnr_values = [psnr(prediction[i], target[i]) for i in range(len(target))]
    ssim_values = [ssim(prediction[i], target[i]) for i in range(len(target))]
    finite_psnr = [value for value in psnr_values if math.isfinite(value)]
    return {
        "frames": float(len(target)),
        "psnr": float(np.mean(finite_psnr)) if finite_psnr else math.inf,
        "ssim": float(np.mean(ssim_values)),
    }


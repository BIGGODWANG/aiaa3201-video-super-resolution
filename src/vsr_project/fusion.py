from __future__ import annotations

import cv2
import numpy as np


def _normalize_map(values: np.ndarray, percentile: float = 95.0) -> np.ndarray:
    scale = float(np.percentile(values, percentile))
    if scale <= 1e-8:
        return np.zeros_like(values, dtype=np.float32)
    return np.clip(values / scale, 0.0, 1.0).astype(np.float32)


def confidence_map_frame(
    stable_frame: np.ndarray,
    perceptual_frame: np.ndarray,
    previous_luma: np.ndarray | None = None,
    use_texture: bool = True,
    use_disagreement: bool = True,
    use_temporal: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the original adaptive-fusion confidence map for one frame."""
    if stable_frame.shape != perceptual_frame.shape:
        raise ValueError(
            f"Shape mismatch: {stable_frame.shape} != {perceptual_frame.shape}"
        )
    stable_luma = cv2.cvtColor(stable_frame, cv2.COLOR_RGB2GRAY)
    texture = np.abs(cv2.Laplacian(stable_luma, cv2.CV_32F, ksize=3))
    texture = _normalize_map(texture)
    disagreement = np.mean(np.abs(perceptual_frame - stable_frame), axis=2)
    disagreement = _normalize_map(disagreement)
    if previous_luma is None:
        temporal_uncertainty = np.zeros_like(stable_luma)
    else:
        temporal_uncertainty = _normalize_map(np.abs(stable_luma - previous_luma))
    confidence = np.ones_like(texture, dtype=np.float32)
    if use_texture:
        confidence *= texture
    if use_disagreement:
        confidence *= 1.0 - disagreement
    if use_temporal:
        confidence *= 1.0 - temporal_uncertainty
    confidence = cv2.GaussianBlur(confidence, (0, 0), 1.2)
    return np.clip(confidence, 0.0, 1.0).astype(np.float32), stable_luma


def adaptive_fusion(
    stable: np.ndarray,
    perceptual: np.ndarray,
    max_weight: float = 0.35,
    use_texture: bool = True,
    use_disagreement: bool = True,
    use_temporal: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    if stable.shape != perceptual.shape:
        raise ValueError(f"Shape mismatch: {stable.shape} != {perceptual.shape}")
    if not 0.0 <= max_weight <= 1.0:
        raise ValueError("max_weight must be in [0, 1]")
    fused = np.empty_like(stable, dtype=np.float32)
    masks = np.empty(stable.shape[:3], dtype=np.float32)
    previous_luma: np.ndarray | None = None
    for index, (stable_frame, perceptual_frame) in enumerate(
        zip(stable, perceptual, strict=True)
    ):
        confidence, stable_luma = confidence_map_frame(
            stable_frame,
            perceptual_frame,
            previous_luma=previous_luma,
            use_texture=use_texture,
            use_disagreement=use_disagreement,
            use_temporal=use_temporal,
        )
        weight = np.clip(max_weight * confidence, 0.0, max_weight).astype(np.float32)
        result = stable_frame * (1.0 - weight[..., None]) + perceptual_frame * weight[..., None]
        fused[index] = np.clip(result, 0.0, 1.0)
        masks[index] = weight
        previous_luma = stable_luma
    return fused, masks


def frequency_residual_fusion_frame(
    stable: np.ndarray,
    perceptual: np.ndarray,
    alpha: float,
    weight: np.ndarray | None = None,
    sigma: float = 1.2,
) -> np.ndarray:
    """Blend only the high-frequency difference between two SR predictions.

    Unlike direct RGB blending, this keeps the stable model's low-frequency
    structure and transfers a controlled fraction of the perceptual model's
    detail residual. ``weight`` is a spatial confidence map in [0, 1].
    """
    if stable.shape != perceptual.shape:
        raise ValueError(f"Shape mismatch: {stable.shape} != {perceptual.shape}")
    if stable.ndim != 3 or stable.shape[-1] != 3:
        raise ValueError("Expected RGB frames with shape HxWx3")
    if alpha < 0.0:
        raise ValueError("alpha must be non-negative")
    if sigma <= 0.0:
        raise ValueError("sigma must be positive")
    if weight is None:
        spatial_weight = 1.0
    else:
        if weight.shape != stable.shape[:2]:
            raise ValueError(
                f"Weight shape mismatch: {weight.shape} != {stable.shape[:2]}"
            )
        spatial_weight = np.clip(weight, 0.0, 1.0)[..., None]

    stable_low = cv2.GaussianBlur(stable, (0, 0), sigma)
    perceptual_low = cv2.GaussianBlur(perceptual, (0, 0), sigma)
    stable_high = stable - stable_low
    perceptual_high = perceptual - perceptual_low
    result = stable + alpha * spatial_weight * (perceptual_high - stable_high)
    return np.clip(result, 0.0, 1.0).astype(np.float32)


def local_oracle_fusion_frame(
    stable: np.ndarray,
    perceptual: np.ndarray,
    target: np.ndarray,
    patch_size: int = 17,
    criterion: str = "rgb",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a GT-assisted local expert oracle for diagnostic analysis.

    The oracle is not a deployable method. It measures the fusion ceiling by
    selecting the expert with lower local MSE around each pixel.
    """
    if stable.shape != perceptual.shape or stable.shape != target.shape:
        raise ValueError("Stable, perceptual, and target frames must match")
    if patch_size < 1 or patch_size % 2 == 0:
        raise ValueError("patch_size must be a positive odd integer")
    if criterion == "rgb":
        stable_error = np.mean((stable - target) ** 2, axis=2)
        perceptual_error = np.mean((perceptual - target) ** 2, axis=2)
    elif criterion == "gradient":
        target_luma = cv2.cvtColor(target, cv2.COLOR_RGB2GRAY)

        def gradient_error(frame: np.ndarray) -> np.ndarray:
            luma = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            error = np.zeros_like(luma)
            for dx, dy in ((1, 0), (0, 1)):
                prediction_gradient = cv2.Sobel(luma, cv2.CV_32F, dx, dy, ksize=3)
                target_gradient = cv2.Sobel(
                    target_luma, cv2.CV_32F, dx, dy, ksize=3
                )
                error += (prediction_gradient - target_gradient) ** 2
            return 0.5 * error

        stable_error = gradient_error(stable)
        perceptual_error = gradient_error(perceptual)
    else:
        raise ValueError("criterion must be 'rgb' or 'gradient'")
    if patch_size > 1:
        kernel = (patch_size, patch_size)
        stable_local = cv2.boxFilter(
            stable_error, -1, kernel, normalize=True, borderType=cv2.BORDER_REFLECT
        )
        perceptual_local = cv2.boxFilter(
            perceptual_error, -1, kernel, normalize=True, borderType=cv2.BORDER_REFLECT
        )
    else:
        stable_local = stable_error
        perceptual_local = perceptual_error
    choose_perceptual = perceptual_local < stable_local
    fused = np.where(choose_perceptual[..., None], perceptual, stable)
    advantage = stable_local - perceptual_local
    return fused.astype(np.float32), choose_perceptual, advantage.astype(np.float32)


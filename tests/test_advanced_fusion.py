import numpy as np
import pytest

from vsr_project.fusion import (
    frequency_residual_fusion_frame,
    local_oracle_fusion_frame,
)


def test_frequency_fusion_zero_alpha_returns_stable() -> None:
    stable = np.full((12, 12, 3), 0.3, dtype=np.float32)
    perceptual = np.random.default_rng(1).random((12, 12, 3), dtype=np.float32)
    result = frequency_residual_fusion_frame(stable, perceptual, alpha=0.0)
    np.testing.assert_allclose(result, stable)


def test_frequency_fusion_rejects_bad_weight_shape() -> None:
    frame = np.zeros((8, 8, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="Weight shape mismatch"):
        frequency_residual_fusion_frame(frame, frame, 0.2, np.zeros((7, 8)))


def test_oracle_selects_lower_error_expert() -> None:
    target = np.zeros((6, 6, 3), dtype=np.float32)
    stable = np.full_like(target, 0.3)
    perceptual = np.full_like(target, 0.1)
    result, mask, advantage = local_oracle_fusion_frame(
        stable, perceptual, target, patch_size=3
    )
    assert np.all(mask)
    assert np.all(advantage > 0)
    np.testing.assert_allclose(result, perceptual)


def test_oracle_supports_gradient_criterion() -> None:
    target = np.zeros((9, 9, 3), dtype=np.float32)
    target[:, 4:] = 1.0
    stable = np.full_like(target, 0.5)
    perceptual = target.copy()
    result, mask, _ = local_oracle_fusion_frame(
        stable, perceptual, target, patch_size=3, criterion="gradient"
    )
    assert np.any(mask)
    np.testing.assert_allclose(result[mask], perceptual[mask])

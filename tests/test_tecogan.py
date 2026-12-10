from __future__ import annotations

import numpy as np
import pytest
import torch

from vsr_project.tecogan import (
    TecoGANNet,
    bicubic_four,
    dense_image_warp,
    infer_tecogan,
    space_to_depth_tf,
    upscale_four,
)


def test_fixed_upsamplers_shape_and_constant() -> None:
    image = torch.full((1, 3, 4, 5), 0.25)
    for output in (upscale_four(image), bicubic_four(image)):
        assert output.shape == (1, 3, 16, 20)
        assert torch.allclose(output, torch.full_like(output, 0.25), atol=1e-6)


def test_space_to_depth_tensorflow_order() -> None:
    image = torch.arange(2 * 2 * 3).reshape(1, 3, 2, 2).float()
    packed = space_to_depth_tf(image, 2)
    expected = image.permute(0, 2, 3, 1).reshape(1, 12, 1, 1)
    assert torch.equal(packed, expected)


def test_dense_warp_zero_flow_is_identity() -> None:
    image = torch.rand(1, 3, 8, 10)
    flow = torch.zeros(1, 2, 8, 10)
    assert torch.allclose(dense_image_warp(image, flow), image, atol=1e-6)


def test_tecogan_step_shape_with_small_frame() -> None:
    model = TecoGANNet().eval()
    current = torch.rand(1, 3, 8, 8)
    with torch.inference_mode():
        first = model.step(current, None, None)
        second = model.step(current, current, first)
    assert first.shape == second.shape == (1, 3, 32, 32)


@pytest.mark.parametrize("warmup_frames", [0, 5])
def test_inference_keeps_raw_feedback_and_clips_exports(warmup_frames: int) -> None:
    class FeedbackProbe:
        def __init__(self):
            self.previous_raw = None
            self.seen = []

        def step(self, current, previous_lr, previous_sr):
            self.seen.append(float(current[0, 0, 0, 0]))
            if self.previous_raw is None:
                assert previous_lr is None and previous_sr is None
            else:
                assert torch.equal(previous_sr, self.previous_raw)
                assert previous_sr.min() < 0 and previous_sr.max() > 1
            raw = current.repeat_interleave(4, 2).repeat_interleave(4, 3) * 4 - 1
            self.previous_raw = raw.clone()
            return raw

    frames = np.broadcast_to(
        np.array([0., 0., 1.], dtype=np.float32)[None, None, None, :],
        (3, 8, 8, 3),
    ).copy()
    frames[:, :, :, 0] = np.arange(3, dtype=np.float32)[:, None, None] / 4
    model = FeedbackProbe()
    output = infer_tecogan(model, frames, torch.device("cpu"), warmup_frames, use_amp=False)
    warmup = min(warmup_frames, len(frames) - 1)
    expected_indices = list(range(warmup, 0, -1)) + list(range(len(frames)))
    assert model.seen == [float(frames[i, 0, 0, 0]) for i in expected_indices]
    expected = np.repeat(np.repeat(frames * 4 - 1, 4, axis=1), 4, axis=2).clip(0, 1)
    np.testing.assert_array_equal(output, expected)
    assert output.dtype == np.float32

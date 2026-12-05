from __future__ import annotations

import torch

from vsr_project.tecogan import (
    TecoGANNet,
    bicubic_four,
    dense_image_warp,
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

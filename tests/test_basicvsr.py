from __future__ import annotations

import torch

from vsr_project.basicvsr import BasicVSRNet, flow_warp


def test_flow_warp_identity() -> None:
    image = torch.rand(1, 3, 8, 10)
    flow = torch.zeros(1, 8, 10, 2)
    warped = flow_warp(image, flow)
    assert torch.allclose(image, warped, atol=1e-6)


def test_basicvsr_shape_with_small_model() -> None:
    model = BasicVSRNet(mid_channels=8, num_blocks=1).eval()
    frames = torch.rand(1, 3, 3, 16, 20)
    with torch.inference_mode():
        output = model(frames)
    assert output.shape == (1, 3, 3, 64, 80)


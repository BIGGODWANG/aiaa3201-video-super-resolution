from __future__ import annotations

import torch

from vsr_project.edvr import EDVRNet, _reflection_indices


def test_edvr_shape_with_small_model() -> None:
    model = EDVRNet(
        mid_channels=8,
        deform_groups=1,
        num_blocks_extraction=1,
        num_blocks_reconstruction=1,
    ).eval()
    frames = torch.rand(1, 5, 3, 8, 8)
    with torch.inference_mode():
        output = model(frames)
    assert output.shape == (1, 3, 32, 32)


def test_reflection_indices() -> None:
    assert _reflection_indices(4) == [
        [2, 1, 0, 1, 2],
        [1, 0, 1, 2, 3],
        [0, 1, 2, 3, 2],
        [1, 2, 3, 2, 1],
    ]

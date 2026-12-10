"""Dependency-light PyTorch inference for the official TecoGAN generator.

The network layout follows ``thunil/TecoGAN`` (Apache-2.0).  The original
checkpoint is TensorFlow 1.x; ``scripts/convert_tecogan_checkpoint.py``
converts its convolution tensors once so normal inference only needs PyTorch.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _legacy_resize_2x(x: torch.Tensor) -> torch.Tensor:
    """Match TF1 ``resize_images(..., align_corners=False)`` at scale two."""
    right = torch.cat((x, x[:, :, :, -1:]), dim=3)
    horizontal = torch.stack(
        (right[:, :, :, :-1], 0.5 * (right[:, :, :, :-1] + right[:, :, :, 1:])),
        dim=4,
    ).flatten(3, 4)
    bottom = torch.cat((horizontal, horizontal[:, :, -1:, :]), dim=2)
    return torch.stack(
        (bottom[:, :, :-1, :], 0.5 * (bottom[:, :, :-1, :] + bottom[:, :, 1:, :])),
        dim=3,
    ).flatten(2, 3)


def upscale_four(x: torch.Tensor) -> torch.Tensor:
    """Exact top-left-aligned 4x bilinear upsampling used for TecoGAN flow."""
    right = torch.cat((x, x[:, :, :, -1:]), dim=3)
    left, right_neighbor = right[:, :, :, :-1], right[:, :, :, 1:]
    horizontal = torch.stack(
        tuple(left * (1.0 - 0.25 * phase) + right_neighbor * (0.25 * phase)
              for phase in range(4)),
        dim=4,
    ).flatten(3, 4)
    bottom = torch.cat((horizontal, horizontal[:, :, -1:, :]), dim=2)
    top, bottom_neighbor = bottom[:, :, :-1, :], bottom[:, :, 1:, :]
    return torch.stack(
        tuple(top * (1.0 - 0.25 * phase) + bottom_neighbor * (0.25 * phase)
              for phase in range(4)),
        dim=3,
    ).flatten(2, 3)


def bicubic_four(x: torch.Tensor) -> torch.Tensor:
    """Exact fixed-ratio Catmull-Rom resize from the official implementation."""
    matrix = x.new_tensor(
        [[0.0, 1.0, 0.0, 0.0],
         [-0.75, 0.0, 0.75, 0.0],
         [1.5, -2.25, 1.5, -0.75],
         [-0.75, 1.25, -1.25, 0.75]]
    )
    ts = x.new_tensor([0.0, 0.25, 0.5, 0.75])
    powers = torch.stack((torch.ones_like(ts), ts, ts.square(), ts.pow(3)), dim=1)
    weights = powers @ matrix

    padded = torch.cat((x[:, :, :1], x, x[:, :, -1:], x[:, :, -1:]), dim=2)
    vertical_bins = [padded[:, :, offset:offset + x.shape[2]] for offset in range(4)]
    vertical = torch.stack(
        [sum(weights[phase, offset] * vertical_bins[offset] for offset in range(4))
         for phase in range(4)],
        dim=3,
    ).flatten(2, 3)

    padded = torch.cat(
        (vertical[:, :, :, :1], vertical, vertical[:, :, :, -1:], vertical[:, :, :, -1:]),
        dim=3,
    )
    horizontal_bins = [padded[:, :, :, offset:offset + x.shape[3]] for offset in range(4)]
    return torch.stack(
        [sum(weights[phase, offset] * horizontal_bins[offset] for offset in range(4))
         for phase in range(4)],
        dim=4,
    ).flatten(3, 4)


def space_to_depth_tf(x: torch.Tensor, block_size: int = 4) -> torch.Tensor:
    """TensorFlow NHWC space-to-depth ordering, returned as NCHW."""
    batch, channels, height, width = x.shape
    if height % block_size or width % block_size:
        raise ValueError("Spatial dimensions must be divisible by block_size")
    packed = x.reshape(
        batch, channels, height // block_size, block_size, width // block_size, block_size
    )
    return packed.permute(0, 2, 4, 3, 5, 1).reshape(
        batch, height // block_size, width // block_size, block_size * block_size * channels
    ).permute(0, 3, 1, 2)


def dense_image_warp(image: torch.Tensor, flow_yx: torch.Tensor) -> torch.Tensor:
    """Match TF ``dense_image_warp``: sample ``image[y-dy, x-dx]``."""
    _, _, height, width = image.shape
    y, x = torch.meshgrid(
        torch.arange(height, device=image.device, dtype=image.dtype),
        torch.arange(width, device=image.device, dtype=image.dtype),
        indexing="ij",
    )
    sample_x = x.unsqueeze(0) - flow_yx[:, 1]
    sample_y = y.unsqueeze(0) - flow_yx[:, 0]
    grid = torch.stack(
        (2.0 * sample_x / max(width - 1, 1) - 1.0,
         2.0 * sample_y / max(height - 1, 1) - 1.0),
        dim=-1,
    )
    return F.grid_sample(
        image, grid, mode="bilinear", padding_mode="border", align_corners=True
    )


def _symmetric_pad_bottom_right(x: torch.Tensor, height: int, width: int) -> torch.Tensor:
    pad_height = height - x.shape[-2]
    pad_width = width - x.shape[-1]
    if pad_height < 0 or pad_width < 0:
        raise ValueError("FNet output is larger than its input")
    if pad_height:
        x = torch.cat((x, x[:, :, -pad_height:, :].flip(2)), dim=2)
    if pad_width:
        x = torch.cat((x, x[:, :, :, -pad_width:].flip(3)), dim=3)
    return x


class _FlowBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, 1, 1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.leaky_relu(self.conv2(F.leaky_relu(self.conv1(x), 0.2)), 0.2)


class TecoFlowNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoders = nn.ModuleList([
            _FlowBlock(6, 32), _FlowBlock(32, 64), _FlowBlock(64, 128)
        ])
        self.decoders = nn.ModuleList([
            _FlowBlock(128, 256), _FlowBlock(256, 128), _FlowBlock(128, 64)
        ])
        self.output_conv1 = nn.Conv2d(64, 32, 3, 1, 1)
        self.output_conv2 = nn.Conv2d(32, 2, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        height, width = x.shape[-2:]
        for block in self.encoders:
            x = F.max_pool2d(block(x), 2, 2)
        for block in self.decoders:
            x = _legacy_resize_2x(block(x))
        x = torch.tanh(self.output_conv2(F.leaky_relu(self.output_conv1(x), 0.2))) * 24.0
        return _symmetric_pad_bottom_right(x, height, width)


class _ResidualBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv2 = nn.Conv2d(64, 64, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(F.relu(self.conv1(x)))


class _SameConvTranspose2d(nn.ConvTranspose2d):
    """TF ``SAME`` stride-2 transpose convolution for an odd 3x3 kernel."""

    def __init__(self, channels: int = 64) -> None:
        super().__init__(channels, channels, 3, stride=2, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        full = super().forward(x)
        return full[:, :, :-1, :-1]


class TecoGenerator(nn.Module):
    def __init__(self, num_blocks: int = 16) -> None:
        super().__init__()
        self.input_conv = nn.Conv2d(51, 64, 3, 1, 1)
        self.resblocks = nn.ModuleList([_ResidualBlock() for _ in range(num_blocks)])
        self.upconv1 = _SameConvTranspose2d(64)
        self.upconv2 = _SameConvTranspose2d(64)
        self.output_conv = nn.Conv2d(64, 3, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lr = x[:, :3]
        features = F.relu(self.input_conv(x))
        for block in self.resblocks:
            features = block(features)
        features = F.relu(self.upconv1(features))
        features = F.relu(self.upconv2(features))
        return self.output_conv(features) + bicubic_four(lr)


class TecoGANNet(nn.Module):
    """Recurrent inference graph consisting of TecoGAN's FNet and generator."""

    def __init__(self, num_blocks: int = 16) -> None:
        super().__init__()
        self.fnet = TecoFlowNet()
        self.generator = TecoGenerator(num_blocks=num_blocks)

    def step(
        self,
        current_lr: torch.Tensor,
        previous_lr: torch.Tensor | None,
        previous_sr: torch.Tensor | None,
    ) -> torch.Tensor:
        if previous_lr is None or previous_sr is None:
            recurrent = current_lr.new_zeros(
                current_lr.shape[0], 48, current_lr.shape[2], current_lr.shape[3]
            )
        else:
            flow_lr = self.fnet(torch.cat((previous_lr, current_lr), dim=1))
            flow_hr = upscale_four(flow_lr * 4.0)
            recurrent = space_to_depth_tf(dense_image_warp(previous_sr, flow_hr), 4)
        return self.generator(torch.cat((current_lr, recurrent), dim=1))


def load_tecogan(checkpoint: str | Path, device: torch.device) -> TecoGANNet:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
    if not isinstance(state, dict):
        raise ValueError("Unsupported TecoGAN checkpoint format")
    model = TecoGANNet()
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def infer_tecogan(
    model: TecoGANNet,
    frames: np.ndarray,
    device: torch.device,
    warmup_frames: int = 5,
    use_amp: bool = True,
) -> np.ndarray:
    """Run recurrent x4 inference with the official symmetric warm-up protocol."""
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError("frames must have shape (T, H, W, 3)")
    if len(frames) == 0:
        raise ValueError("frames must not be empty")
    warmup = min(max(warmup_frames, 0), len(frames) - 1)
    indices = list(range(warmup, 0, -1)) + list(range(len(frames)))
    tensor = torch.from_numpy(frames.transpose(0, 3, 1, 2)).to(device)
    outputs: list[np.ndarray] = []
    previous_lr: torch.Tensor | None = None
    previous_sr: torch.Tensor | None = None
    amp_enabled = use_amp and device.type == "cuda"
    for position, index in enumerate(indices):
        current_lr = tensor[index:index + 1]
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=amp_enabled
        ):
            current_sr = model.step(current_lr, previous_lr, previous_sr)
        # Official inference feeds the raw generator state into the next frame.
        # Clamp only exported images; clipping feedback changes the recurrence.
        if position >= warmup:
            outputs.append(
                current_sr.clamp(0.0, 1.0)[0].permute(1, 2, 0).float().cpu().numpy()
            )
        previous_lr, previous_sr = current_lr, current_sr
    return np.stack(outputs).astype(np.float32, copy=False)

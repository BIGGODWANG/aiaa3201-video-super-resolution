# Copyright (c) OpenMMLab. All rights reserved.
# Dependency-light adaptation under the Apache License 2.0. See THIRD_PARTY.md.
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def flow_warp(
    x: torch.Tensor,
    flow: torch.Tensor,
    padding_mode: str = "zeros",
) -> torch.Tensor:
    if x.shape[-2:] != flow.shape[1:3]:
        raise ValueError(f"Spatial mismatch: {x.shape[-2:]} != {flow.shape[1:3]}")
    _, _, height, width = x.shape
    grid_y, grid_x = torch.meshgrid(
        torch.arange(height, device=flow.device, dtype=x.dtype),
        torch.arange(width, device=flow.device, dtype=x.dtype),
        indexing="ij",
    )
    grid = torch.stack((grid_x, grid_y), dim=2)
    grid_flow = grid + flow
    grid_x_norm = 2.0 * grid_flow[..., 0] / max(width - 1, 1) - 1.0
    grid_y_norm = 2.0 * grid_flow[..., 1] / max(height - 1, 1) - 1.0
    sampling_grid = torch.stack((grid_x_norm, grid_y_norm), dim=3).to(x.dtype)
    return F.grid_sample(
        x,
        sampling_grid,
        mode="bilinear",
        padding_mode=padding_mode,
        align_corners=True,
    )


class ResidualBlockNoBN(nn.Module):
    def __init__(self, mid_channels: int = 64) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(mid_channels, mid_channels, 3, 1, 1, bias=True)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, 3, 1, 1, bias=True)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(self.relu(self.conv1(x)))


class PixelShufflePack(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, scale_factor: int, upsample_kernel: int
    ) -> None:
        super().__init__()
        self.upsample_conv = nn.Conv2d(
            in_channels,
            out_channels * scale_factor * scale_factor,
            upsample_kernel,
            padding=(upsample_kernel - 1) // 2,
        )
        self.scale_factor = scale_factor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.pixel_shuffle(self.upsample_conv(x), self.scale_factor)


class ResidualBlocksWithInputConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int = 64, num_blocks: int = 30) -> None:
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=True),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Sequential(*[ResidualBlockNoBN(out_channels) for _ in range(num_blocks)]),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.main(feat)


class SPyNetBasicModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        channels = [8, 32, 64, 32, 16, 2]
        self.basic_module = nn.Sequential(
            *[
                _CheckpointConvModule(
                    in_channels,
                    out_channels,
                    activate=index < len(channels) - 2,
                )
                for index, (in_channels, out_channels) in enumerate(
                    zip(channels[:-1], channels[1:])
                )
            ]
        )

    def forward(self, tensor_input: torch.Tensor) -> torch.Tensor:
        return self.basic_module(tensor_input)


class _CheckpointConvModule(nn.Module):
    """Minimal MMCV ConvModule layout retaining the `.conv` state keys."""

    def __init__(self, in_channels: int, out_channels: int, activate: bool) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 7, 1, 3, bias=True)
        self.activate = nn.ReLU(inplace=True) if activate else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activate(self.conv(x))


class SPyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.basic_module = nn.ModuleList([SPyNetBasicModule() for _ in range(6)])
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def compute_flow(self, ref: torch.Tensor, supp: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = ref.shape
        refs = [(ref - self.mean) / self.std]
        supps = [(supp - self.mean) / self.std]
        for _ in range(5):
            refs.append(F.avg_pool2d(refs[-1], 2, 2, count_include_pad=False))
            supps.append(F.avg_pool2d(supps[-1], 2, 2, count_include_pad=False))
        refs.reverse()
        supps.reverse()
        flow = ref.new_zeros(batch, 2, height // 32, width // 32)
        for level, (ref_level, supp_level) in enumerate(zip(refs, supps, strict=True)):
            if level == 0:
                flow_up = flow
            else:
                flow_up = F.interpolate(
                    flow, scale_factor=2, mode="bilinear", align_corners=True
                ) * 2.0
            warped = flow_warp(
                supp_level, flow_up.permute(0, 2, 3, 1), padding_mode="border"
            )
            flow = flow_up + self.basic_module[level](
                torch.cat([ref_level, warped, flow_up], dim=1)
            )
        return flow

    def forward(self, ref: torch.Tensor, supp: torch.Tensor) -> torch.Tensor:
        height, width = ref.shape[-2:]
        width_up = width if width % 32 == 0 else 32 * (width // 32 + 1)
        height_up = height if height % 32 == 0 else 32 * (height // 32 + 1)
        ref_up = F.interpolate(ref, size=(height_up, width_up), mode="bilinear", align_corners=False)
        supp_up = F.interpolate(
            supp, size=(height_up, width_up), mode="bilinear", align_corners=False
        )
        flow = F.interpolate(
            self.compute_flow(ref_up, supp_up),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        flow[:, 0] *= width / width_up
        flow[:, 1] *= height / height_up
        return flow


class BasicVSRNet(nn.Module):
    """Checkpoint-compatible x4 BasicVSR generator."""

    def __init__(self, mid_channels: int = 64, num_blocks: int = 30) -> None:
        super().__init__()
        self.mid_channels = mid_channels
        self.spynet = SPyNet()
        self.backward_resblocks = ResidualBlocksWithInputConv(
            mid_channels + 3, mid_channels, num_blocks
        )
        self.forward_resblocks = ResidualBlocksWithInputConv(
            mid_channels + 3, mid_channels, num_blocks
        )
        self.fusion = nn.Conv2d(mid_channels * 2, mid_channels, 1, 1, 0, bias=True)
        self.upsample1 = PixelShufflePack(mid_channels, mid_channels, 2, 3)
        self.upsample2 = PixelShufflePack(mid_channels, 64, 2, 3)
        self.conv_hr = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv_last = nn.Conv2d(64, 3, 3, 1, 1)
        self.img_upsample = nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

    def compute_flow(self, lrs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, time, channels, height, width = lrs.shape
        first = lrs[:, :-1].reshape(-1, channels, height, width)
        second = lrs[:, 1:].reshape(-1, channels, height, width)
        backward = self.spynet(first, second).view(batch, time - 1, 2, height, width)
        forward = self.spynet(second, first).view(batch, time - 1, 2, height, width)
        return forward, backward

    def forward(self, lrs: torch.Tensor) -> torch.Tensor:
        batch, time, _, height, width = lrs.shape
        flows_forward, flows_backward = self.compute_flow(lrs)
        outputs: list[torch.Tensor] = []
        feat_prop = lrs.new_zeros(batch, self.mid_channels, height, width)
        for index in range(time - 1, -1, -1):
            if index < time - 1:
                feat_prop = flow_warp(
                    feat_prop, flows_backward[:, index].permute(0, 2, 3, 1)
                )
            feat_prop = self.backward_resblocks(torch.cat([lrs[:, index], feat_prop], dim=1))
            outputs.append(feat_prop)
        outputs.reverse()

        feat_prop = torch.zeros_like(feat_prop)
        for index in range(time):
            lr_current = lrs[:, index]
            if index > 0:
                feat_prop = flow_warp(
                    feat_prop, flows_forward[:, index - 1].permute(0, 2, 3, 1)
                )
            feat_prop = self.forward_resblocks(torch.cat([lr_current, feat_prop], dim=1))
            out = self.lrelu(self.fusion(torch.cat([outputs[index], feat_prop], dim=1)))
            out = self.lrelu(self.upsample1(out))
            out = self.lrelu(self.upsample2(out))
            out = self.lrelu(self.conv_hr(out))
            outputs[index] = self.conv_last(out) + self.img_upsample(lr_current)
        return torch.stack(outputs, dim=1)


def _extract_generator_state(payload: object) -> dict[str, torch.Tensor]:
    if not isinstance(payload, dict):
        raise ValueError("Unsupported BasicVSR checkpoint format")
    state = payload.get("state_dict", payload.get("params", payload.get("model_state_dict", payload)))
    if not isinstance(state, dict):
        raise ValueError("Checkpoint does not contain a state dictionary")
    prefixes = ("module.generator.", "generator.", "module.")
    cleaned: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        new_key = key
        for prefix in prefixes:
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix) :]
                break
        cleaned[new_key] = value
    return cleaned


def load_basicvsr(checkpoint: str | Path, device: torch.device) -> BasicVSRNet:
    model = BasicVSRNet()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = _extract_generator_state(payload)
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [key for key in missing if not key.endswith("num_batches_tracked")]
    if missing or unexpected:
        raise RuntimeError(
            f"Checkpoint is not compatible with BasicVSRNet; missing={missing[:8]}, "
            f"unexpected={unexpected[:8]}"
        )
    return model.to(device).eval()


@torch.inference_mode()
def infer_basicvsr(
    model: BasicVSRNet,
    frames: np.ndarray,
    device: torch.device,
    chunk_frames: int = 20,
    overlap: int = 2,
    use_amp: bool = True,
) -> np.ndarray:
    if chunk_frames <= overlap * 2:
        raise ValueError("chunk_frames must be larger than twice the overlap")
    height, width = frames.shape[1:3]
    outputs = np.empty((len(frames), height * 4, width * 4, 3), dtype=np.float32)
    start = 0
    while start < len(frames):
        stop = min(len(frames), start + chunk_frames)
        chunk_start = max(0, start - overlap)
        chunk_stop = min(len(frames), stop + overlap)
        chunk = torch.from_numpy(frames[chunk_start:chunk_stop].transpose(0, 3, 1, 2))
        chunk = chunk.unsqueeze(0).to(device)
        amp_enabled = use_amp and device.type == "cuda"
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            prediction = model(chunk).squeeze(0).clamp(0.0, 1.0)
        left_trim = start - chunk_start
        right_trim = chunk_stop - stop
        if right_trim:
            prediction = prediction[left_trim:-right_trim]
        else:
            prediction = prediction[left_trim:]
        outputs[start:stop] = prediction.permute(0, 2, 3, 1).float().cpu().numpy()
        start = stop
    return outputs


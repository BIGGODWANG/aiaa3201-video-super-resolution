# Copyright (c) OpenMMLab. All rights reserved.
# Dependency-light adaptation under the Apache License 2.0. See THIRD_PARTY.md.
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import deform_conv2d

from .basicvsr import PixelShufflePack, ResidualBlockNoBN


class ConvAct(nn.Module):
    """Small MMCV ConvModule-compatible wrapper used by official weights."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        activate: bool = True,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.activate = (
            nn.LeakyReLU(negative_slope=0.1, inplace=True)
            if activate
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activate(self.conv(x))


class ModulatedDCNPack(nn.Module):
    """Checkpoint-compatible DCNv2 pack backed by torchvision's CUDA op."""

    def __init__(self, channels: int = 64, deform_groups: int = 8) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(channels, channels, 3, 3))
        self.bias = nn.Parameter(torch.empty(channels))
        self.conv_offset = nn.Conv2d(
            channels, deform_groups * 3 * 3 * 3, 3, 1, 1
        )

    def forward(self, x: torch.Tensor, extra_feat: torch.Tensor) -> torch.Tensor:
        offset_mask = self.conv_offset(extra_feat)
        offset_y, offset_x, mask = torch.chunk(offset_mask, 3, dim=1)
        offset = torch.cat((offset_y, offset_x), dim=1)
        return deform_conv2d(
            x,
            offset,
            self.weight,
            self.bias,
            stride=(1, 1),
            padding=(1, 1),
            dilation=(1, 1),
            mask=torch.sigmoid(mask),
        )


class PCDAlignment(nn.Module):
    def __init__(self, mid_channels: int = 64, deform_groups: int = 8) -> None:
        super().__init__()
        self.offset_conv1 = nn.ModuleDict()
        self.offset_conv2 = nn.ModuleDict()
        self.offset_conv3 = nn.ModuleDict()
        self.dcn_pack = nn.ModuleDict()
        self.feat_conv = nn.ModuleDict()
        for index in range(3, 0, -1):
            level = f"l{index}"
            self.offset_conv1[level] = ConvAct(mid_channels * 2, mid_channels, 3, padding=1)
            self.offset_conv2[level] = ConvAct(
                mid_channels if index == 3 else mid_channels * 2,
                mid_channels,
                3,
                padding=1,
            )
            if index < 3:
                self.offset_conv3[level] = ConvAct(mid_channels, mid_channels, 3, padding=1)
                self.feat_conv[level] = ConvAct(
                    mid_channels * 2,
                    mid_channels,
                    3,
                    padding=1,
                    activate=index == 2,
                )
            self.dcn_pack[level] = ModulatedDCNPack(mid_channels, deform_groups)

        self.cas_offset_conv1 = ConvAct(mid_channels * 2, mid_channels, 3, padding=1)
        self.cas_offset_conv2 = ConvAct(mid_channels, mid_channels, 3, padding=1)
        self.cas_dcnpack = ModulatedDCNPack(mid_channels, deform_groups)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

    def forward(
        self,
        neighbor_feats: list[torch.Tensor],
        ref_feats: list[torch.Tensor],
    ) -> torch.Tensor:
        upsampled_offset = None
        upsampled_feat = None
        feat = neighbor_feats[-1]
        for index in range(3, 0, -1):
            level = f"l{index}"
            offset = self.offset_conv1[level](
                torch.cat([neighbor_feats[index - 1], ref_feats[index - 1]], dim=1)
            )
            if index == 3:
                offset = self.offset_conv2[level](offset)
            else:
                assert upsampled_offset is not None and upsampled_feat is not None
                offset = self.offset_conv2[level](
                    torch.cat([offset, upsampled_offset], dim=1)
                )
                offset = self.offset_conv3[level](offset)
            feat = self.dcn_pack[level](neighbor_feats[index - 1], offset)
            if index == 3:
                feat = self.lrelu(feat)
            else:
                feat = self.feat_conv[level](torch.cat([feat, upsampled_feat], dim=1))
            if index > 1:
                upsampled_offset = (
                    F.interpolate(offset, scale_factor=2, mode="bilinear", align_corners=False)
                    * 2.0
                )
                upsampled_feat = F.interpolate(
                    feat, scale_factor=2, mode="bilinear", align_corners=False
                )

        offset = self.cas_offset_conv2(
            self.cas_offset_conv1(torch.cat([feat, ref_feats[0]], dim=1))
        )
        return self.lrelu(self.cas_dcnpack(feat, offset))


class TSAFusion(nn.Module):
    def __init__(self, mid_channels: int = 64, num_frames: int = 5) -> None:
        super().__init__()
        self.center_frame_idx = num_frames // 2
        self.temporal_attn1 = nn.Conv2d(mid_channels, mid_channels, 3, padding=1)
        self.temporal_attn2 = nn.Conv2d(mid_channels, mid_channels, 3, padding=1)
        self.feat_fusion = ConvAct(num_frames * mid_channels, mid_channels, 1)
        self.max_pool = nn.MaxPool2d(3, stride=2, padding=1)
        self.avg_pool = nn.AvgPool2d(3, stride=2, padding=1)
        self.spatial_attn1 = ConvAct(num_frames * mid_channels, mid_channels, 1)
        self.spatial_attn2 = ConvAct(mid_channels * 2, mid_channels, 1)
        self.spatial_attn3 = ConvAct(mid_channels, mid_channels, 3, padding=1)
        self.spatial_attn4 = ConvAct(mid_channels, mid_channels, 1)
        self.spatial_attn5 = nn.Conv2d(mid_channels, mid_channels, 3, padding=1)
        self.spatial_attn_l1 = ConvAct(mid_channels, mid_channels, 1)
        self.spatial_attn_l2 = ConvAct(mid_channels * 2, mid_channels, 3, padding=1)
        self.spatial_attn_l3 = ConvAct(mid_channels, mid_channels, 3, padding=1)
        self.spatial_attn_add1 = ConvAct(mid_channels, mid_channels, 1)
        self.spatial_attn_add2 = nn.Conv2d(mid_channels, mid_channels, 1)

    def forward(self, aligned_feat: torch.Tensor) -> torch.Tensor:
        batch, time, channels, height, width = aligned_feat.shape
        embedding_ref = self.temporal_attn1(aligned_feat[:, self.center_frame_idx].clone())
        embedding = self.temporal_attn2(
            aligned_feat.reshape(-1, channels, height, width)
        ).reshape(batch, time, channels, height, width)
        correlations = [
            torch.sum(embedding[:, index] * embedding_ref, dim=1, keepdim=True)
            for index in range(time)
        ]
        correlation = torch.sigmoid(torch.cat(correlations, dim=1))
        correlation = (
            correlation.unsqueeze(2)
            .expand(batch, time, channels, height, width)
            .reshape(batch, -1, height, width)
        )
        aligned = aligned_feat.reshape(batch, -1, height, width) * correlation
        feat = self.feat_fusion(aligned)

        attn = self.spatial_attn1(aligned)
        attn = self.spatial_attn2(
            torch.cat([self.max_pool(attn), self.avg_pool(attn)], dim=1)
        )
        attn_level = self.spatial_attn_l1(attn)
        attn_level = self.spatial_attn_l2(
            torch.cat([self.max_pool(attn_level), self.avg_pool(attn_level)], dim=1)
        )
        attn_level = self.spatial_attn_l3(attn_level)
        attn_level = F.interpolate(
            attn_level, scale_factor=2, mode="bilinear", align_corners=False
        )
        attn = self.spatial_attn3(attn) + attn_level
        attn = self.spatial_attn4(attn)
        attn = F.interpolate(attn, scale_factor=2, mode="bilinear", align_corners=False)
        attn = self.spatial_attn5(attn)
        attn_add = self.spatial_attn_add2(self.spatial_attn_add1(attn))
        return feat * torch.sigmoid(attn) * 2.0 + attn_add


class EDVRNet(nn.Module):
    """Official EDVR-M x4 architecture for five-frame sliding windows."""

    def __init__(
        self,
        mid_channels: int = 64,
        num_frames: int = 5,
        deform_groups: int = 8,
        num_blocks_extraction: int = 5,
        num_blocks_reconstruction: int = 10,
    ) -> None:
        super().__init__()
        self.center_frame_idx = num_frames // 2
        self.conv_first = nn.Conv2d(3, mid_channels, 3, 1, 1)
        self.feature_extraction = nn.Sequential(
            *[ResidualBlockNoBN(mid_channels) for _ in range(num_blocks_extraction)]
        )
        self.feat_l2_conv1 = ConvAct(mid_channels, mid_channels, 3, 2, 1)
        self.feat_l2_conv2 = ConvAct(mid_channels, mid_channels, 3, 1, 1)
        self.feat_l3_conv1 = ConvAct(mid_channels, mid_channels, 3, 2, 1)
        self.feat_l3_conv2 = ConvAct(mid_channels, mid_channels, 3, 1, 1)
        self.pcd_alignment = PCDAlignment(mid_channels, deform_groups)
        self.fusion = TSAFusion(mid_channels, num_frames)
        self.reconstruction = nn.Sequential(
            *[ResidualBlockNoBN(mid_channels) for _ in range(num_blocks_reconstruction)]
        )
        self.upsample1 = PixelShufflePack(mid_channels, mid_channels, 2, 3)
        self.upsample2 = PixelShufflePack(mid_channels, 64, 2, 3)
        self.conv_hr = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv_last = nn.Conv2d(64, 3, 3, 1, 1)
        self.img_upsample = nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, time, channels, height, width = x.shape
        if height % 4 or width % 4:
            raise ValueError("EDVR input height and width must be multiples of four")
        x_center = x[:, self.center_frame_idx].contiguous()
        l1_feat = self.lrelu(self.conv_first(x.reshape(-1, channels, height, width)))
        l1_feat = self.feature_extraction(l1_feat)
        l2_feat = self.feat_l2_conv2(self.feat_l2_conv1(l1_feat))
        l3_feat = self.feat_l3_conv2(self.feat_l3_conv1(l2_feat))
        l1_feat = l1_feat.reshape(batch, time, -1, height, width)
        l2_feat = l2_feat.reshape(batch, time, -1, height // 2, width // 2)
        l3_feat = l3_feat.reshape(batch, time, -1, height // 4, width // 4)
        ref_feats = [
            l1_feat[:, self.center_frame_idx].clone(),
            l2_feat[:, self.center_frame_idx].clone(),
            l3_feat[:, self.center_frame_idx].clone(),
        ]
        aligned = []
        for index in range(time):
            aligned.append(
                self.pcd_alignment(
                    [l1_feat[:, index], l2_feat[:, index], l3_feat[:, index]],
                    ref_feats,
                )
            )
        feat = self.fusion(torch.stack(aligned, dim=1))
        out = self.reconstruction(feat)
        out = self.lrelu(self.upsample1(out))
        out = self.lrelu(self.upsample2(out))
        out = self.lrelu(self.conv_hr(out))
        return self.conv_last(out) + self.img_upsample(x_center)


def load_edvr(checkpoint: str | Path, device: torch.device) -> EDVRNet:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError("Unsupported EDVR checkpoint format")
    state = payload.get("state_dict", payload)
    if not isinstance(state, dict):
        raise ValueError("EDVR checkpoint does not contain a state dictionary")
    cleaned = {
        (key[len("generator.") :] if key.startswith("generator.") else key): value
        for key, value in state.items()
    }
    model = EDVRNet()
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"Checkpoint is not compatible with EDVRNet; missing={missing[:8]}, "
            f"unexpected={unexpected[:8]}"
        )
    return model.to(device).eval()


def _reflection_indices(length: int, radius: int = 2) -> list[list[int]]:
    if length < 2:
        return [[0] * (radius * 2 + 1)]
    indices: list[list[int]] = []
    period = 2 * length - 2
    for center in range(length):
        window = []
        for raw in range(center - radius, center + radius + 1):
            folded = raw % period
            window.append(folded if folded < length else period - folded)
        indices.append(window)
    return indices


@torch.inference_mode()
def infer_edvr(
    model: EDVRNet,
    frames: np.ndarray,
    device: torch.device,
    batch_size: int = 1,
    use_amp: bool = True,
) -> np.ndarray:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    height, width = frames.shape[1:3]
    pad_h = (-height) % 4
    pad_w = (-width) % 4
    tensor = torch.from_numpy(frames.transpose(0, 3, 1, 2))
    windows = _reflection_indices(len(frames))
    outputs: list[torch.Tensor] = []
    amp_enabled = use_amp and device.type == "cuda"
    for start in range(0, len(frames), batch_size):
        selected = [
            tensor[windows[index]]
            for index in range(start, min(len(frames), start + batch_size))
        ]
        batch = torch.stack(selected, dim=0).to(device)
        if pad_h or pad_w:
            flat = batch.reshape(-1, 3, height, width)
            flat = F.pad(flat, (0, pad_w, 0, pad_h), mode="reflect")
            batch = flat.reshape(batch.shape[0], 5, 3, height + pad_h, width + pad_w)
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=amp_enabled
        ):
            prediction = model(batch).clamp(0.0, 1.0)
        prediction = prediction[..., : height * 4, : width * 4]
        outputs.append(prediction.float().cpu())
    return torch.cat(outputs, dim=0).permute(0, 2, 3, 1).numpy()

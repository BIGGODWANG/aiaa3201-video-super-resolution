# Copyright (c) OpenMMLab. All rights reserved.
# Apache-2.0 adaptation of MMagic BasicVSRPlusPlusNet for torchvision DCNv2.
# Source and checkpoint provenance: THIRD_PARTY.md.
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import deform_conv2d

from .backbone import SPyNet, PixelShufflePack, ResidualBlocksWithInputConv, flow_warp
from .backbone import _extract_generator_state, infer_recurrent


class SecondOrderDeformableAlignment(nn.Module):
    def __init__(self, channels=64, deform_groups=16, max_residue=10):
        super().__init__()
        self.max_residue = max_residue
        self.weight = nn.Parameter(torch.empty(channels, 2 * channels, 3, 3))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.conv_offset = nn.Sequential(
            nn.Conv2d(3 * channels + 4, channels, 3, 1, 1), nn.LeakyReLU(.1, True),
            nn.Conv2d(channels, channels, 3, 1, 1), nn.LeakyReLU(.1, True),
            nn.Conv2d(channels, channels, 3, 1, 1), nn.LeakyReLU(.1, True),
            nn.Conv2d(channels, 27 * deform_groups, 3, 1, 1))

    def forward(self, x, condition, flow1, flow2):
        first, second, mask = self.conv_offset(torch.cat([condition, flow1, flow2], 1)).chunk(3, 1)
        off1, off2 = (self.max_residue * torch.tanh(torch.cat([first, second], 1))).chunk(2, 1)
        off1 = off1 + flow1.flip(1).repeat(1, off1.shape[1] // 2, 1, 1)
        off2 = off2 + flow2.flip(1).repeat(1, off2.shape[1] // 2, 1, 1)
        # DCNv2 in float32 also works when surrounding convolutions use AMP.
        with torch.autocast(device_type=x.device.type, enabled=False):
            result = deform_conv2d(x.float(), torch.cat([off1, off2], 1).float(),
                                   self.weight.float(), self.bias.float(), padding=(1, 1),
                                   mask=mask.sigmoid().float())
        return result.to(x.dtype)


class BasicVSRPlusPlusNet(nn.Module):
    def __init__(self, channels=64, num_blocks=7):
        super().__init__()
        self.mid_channels = channels
        self.spynet = SPyNet()
        self.feat_extract = ResidualBlocksWithInputConv(3, channels, 5)
        self.deform_align, self.backbone = nn.ModuleDict(), nn.ModuleDict()
        for i, name in enumerate(['backward_1', 'forward_1', 'backward_2', 'forward_2']):
            self.deform_align[name] = SecondOrderDeformableAlignment(channels)
            self.backbone[name] = ResidualBlocksWithInputConv((2 + i) * channels, channels, num_blocks)
        self.reconstruction = ResidualBlocksWithInputConv(5 * channels, channels, 5)
        self.upsample1 = PixelShufflePack(channels, channels, 2, 3)
        self.upsample2 = PixelShufflePack(channels, 64, 2, 3)
        self.conv_hr, self.conv_last = nn.Conv2d(64, 64, 3, 1, 1), nn.Conv2d(64, 3, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(.1, True)

    def propagate(self, features, flows, name):
        n, steps, _, h, w = flows.shape
        indices = list(range(steps + 1))
        if 'backward' in name:
            indices.reverse()
        propagated = flows.new_zeros(n, self.mid_channels, h, w)
        features[name] = []
        for i, index in enumerate(indices):
            current = features['spatial'][index]
            if i:
                flow_index = index if 'backward' in name else index - 1
                flow1 = flows[:, flow_index]
                cond1 = flow_warp(propagated, flow1.permute(0, 2, 3, 1))
                feat2 = torch.zeros_like(propagated)
                flow2 = torch.zeros_like(flow1)
                cond2 = torch.zeros_like(cond1)
                if i > 1:
                    feat2 = features[name][-2]
                    previous_index = indices[i-1] if 'backward' in name else indices[i-1] - 1
                    flow2 = flow1 + flow_warp(flows[:, previous_index], flow1.permute(0, 2, 3, 1))
                    cond2 = flow_warp(feat2, flow2.permute(0, 2, 3, 1))
                propagated = self.deform_align[name](torch.cat([propagated, feat2], 1),
                    torch.cat([cond1, current, cond2], 1), flow1, flow2)
            combined = [current] + [features[k][index] for k in features if k not in ['spatial', name]] + [propagated]
            propagated = propagated + self.backbone[name](torch.cat(combined, 1))
            features[name].append(propagated)
        if 'backward' in name:
            features[name].reverse()

    def forward(self, frames):
        n, t, c, h, w = frames.shape
        if t < 2 or min(h, w) < 64:
            raise ValueError('BasicVSR++ requires >=2 frames and LR dimensions >=64')
        spatial = self.feat_extract(frames.reshape(-1, c, h, w)).reshape(n, t, -1, h, w)
        features = {'spatial': list(spatial.unbind(1))}
        one, two = frames[:, :-1].reshape(-1, c, h, w), frames[:, 1:].reshape(-1, c, h, w)
        backward = self.spynet(one, two).reshape(n, t-1, 2, h, w)
        forward = self.spynet(two, one).reshape(n, t-1, 2, h, w)
        for name in self.backbone:
            self.propagate(features, backward if 'backward' in name else forward, name)
        outputs = []
        for index in range(t):
            hr = self.reconstruction(torch.cat([features[k][index] for k in features], 1))
            hr = self.lrelu(self.upsample1(hr))
            hr = self.lrelu(self.upsample2(hr))
            hr = self.conv_last(self.lrelu(self.conv_hr(hr)))
            outputs.append(hr + F.interpolate(frames[:, index], scale_factor=4, mode='bilinear', align_corners=False))
        return torch.stack(outputs, 1)


def load_basicvsr_pp(checkpoint: str | Path, device: torch.device):
    model = BasicVSRPlusPlusNet()
    state = _extract_generator_state(torch.load(checkpoint, map_location='cpu', weights_only=False))
    state.pop('step_counter', None)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def infer_basicvsr_pp(model, frames: np.ndarray, device, chunk_frames=14, overlap=3, use_amp=False):
    return infer_recurrent(model, frames, device, chunk_frames=chunk_frames, overlap=overlap, use_amp=use_amp)

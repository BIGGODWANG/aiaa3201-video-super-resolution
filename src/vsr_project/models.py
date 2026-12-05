from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.1 * self.body(x)


class CompactEDSR(nn.Module):
    def __init__(self, scale: int = 4, channels: int = 48, blocks: int = 8) -> None:
        super().__init__()
        if scale not in {2, 4}:
            raise ValueError("CompactEDSR currently supports scale 2 or 4")
        self.scale = scale
        self.head = nn.Conv2d(3, channels, 3, padding=1)
        self.body = nn.Sequential(*[ResidualBlock(channels) for _ in range(blocks)])
        self.body_tail = nn.Conv2d(channels, channels, 3, padding=1)
        upsample_layers: list[nn.Module] = []
        for _ in range(scale.bit_length() - 1):
            upsample_layers.extend(
                [nn.Conv2d(channels, channels * 4, 3, padding=1), nn.PixelShuffle(2), nn.ReLU(True)]
            )
        self.upsample = nn.Sequential(*upsample_layers)
        self.tail = nn.Conv2d(channels, 3, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.head(x)
        residual = self.body_tail(self.body(features))
        base = F.interpolate(x, scale_factor=self.scale, mode="bicubic", align_corners=False)
        # Keep the regression head unconstrained during training; clipping here
        # would zero gradients for initially negative pixels. Inference clips
        # the returned RGB array to the valid display range.
        return base + self.tail(self.upsample(features + residual))


def load_compact_edsr(
    checkpoint: str | Path, scale: int, device: torch.device
) -> CompactEDSR:
    model = CompactEDSR(scale=scale)
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    if isinstance(payload, dict):
        state = payload.get("model_state_dict", payload.get("state_dict", payload))
    else:
        raise ValueError("Unsupported checkpoint format")
    model.load_state_dict(state)
    model.to(device).eval()
    return model


@torch.inference_mode()
def infer_sequence(
    model: nn.Module, frames: np.ndarray, device: torch.device
) -> np.ndarray:
    output: np.ndarray | None = None
    for index, frame in enumerate(frames):
        tensor = torch.from_numpy(frame.transpose(2, 0, 1)).unsqueeze(0).to(device)
        prediction = model(tensor).squeeze(0).permute(1, 2, 0).cpu().numpy()
        prediction = np.clip(prediction, 0.0, 1.0).astype(np.float32, copy=False)
        if output is None:
            output = np.empty((len(frames), *prediction.shape), dtype=np.float32)
        output[index] = prediction
    if output is None:
        raise ValueError("frames must contain at least one image")
    return output


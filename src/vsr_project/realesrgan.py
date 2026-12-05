from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def load_realesrgan(checkpoint: str | Path, device: torch.device):
    try:
        from spandrel import ModelLoader
    except ImportError as error:
        raise RuntimeError(
            "Real-ESRGAN inference requires spandrel. Install it in the project environment."
        ) from error
    descriptor = ModelLoader().load_from_file(str(checkpoint))
    descriptor.to(device).eval()
    return descriptor


def _run_tile(model, tile: torch.Tensor, use_amp: bool) -> torch.Tensor:
    device = tile.device
    with torch.autocast(
        device_type=device.type,
        dtype=torch.float16,
        enabled=use_amp and device.type == "cuda",
    ):
        return model(tile).clamp(0.0, 1.0)


@torch.inference_mode()
def infer_realesrgan(
    model,
    frames: np.ndarray,
    device: torch.device,
    scale: int = 4,
    tile_size: int = 256,
    tile_overlap: int = 16,
    use_amp: bool = True,
) -> np.ndarray:
    height, width = frames.shape[1:3]
    outputs = np.empty((len(frames), height * scale, width * scale, 3), dtype=np.float32)
    for index, frame in enumerate(frames):
        tensor = torch.from_numpy(frame.transpose(2, 0, 1)).unsqueeze(0).to(device)
        _, _, height, width = tensor.shape
        if tile_size <= 0 or (height <= tile_size and width <= tile_size):
            prediction = _run_tile(model, tensor, use_amp)
        else:
            prediction = torch.zeros(
                (1, 3, height * scale, width * scale), device=device, dtype=torch.float32
            )
            weights = torch.zeros_like(prediction)
            stride = tile_size - tile_overlap
            for top in range(0, height, stride):
                for left in range(0, width, stride):
                    bottom = min(top + tile_size, height)
                    right = min(left + tile_size, width)
                    top0 = max(0, bottom - tile_size)
                    left0 = max(0, right - tile_size)
                    tile = tensor[:, :, top0:bottom, left0:right]
                    tile_output = _run_tile(model, tile, use_amp).float()
                    out_top, out_left = top0 * scale, left0 * scale
                    out_bottom, out_right = bottom * scale, right * scale
                    prediction[:, :, out_top:out_bottom, out_left:out_right] += tile_output
                    weights[:, :, out_top:out_bottom, out_left:out_right] += 1.0
            prediction = prediction / weights.clamp_min(1.0)
        outputs[index] = prediction.squeeze(0).permute(1, 2, 0).float().cpu().numpy()
    return outputs


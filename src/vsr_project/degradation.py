from __future__ import annotations

import cv2
import numpy as np


def crop_to_scale(frames: np.ndarray, scale: int) -> np.ndarray:
    if scale < 2:
        raise ValueError("Scale must be at least 2")
    height, width = frames.shape[1:3]
    cropped_height = height - height % scale
    cropped_width = width - width % scale
    if cropped_height == 0 or cropped_width == 0:
        raise ValueError("Frames are smaller than the requested scale")
    return frames[:, :cropped_height, :cropped_width]


def synthetic_lr(frames: np.ndarray, scale: int) -> tuple[np.ndarray, np.ndarray]:
    gt = crop_to_scale(frames, scale)
    height, width = gt.shape[1:3]
    lr = np.stack(
        [
            cv2.resize(frame, (width // scale, height // scale), interpolation=cv2.INTER_AREA)
            for frame in gt
        ],
        axis=0,
    )
    return lr.astype(np.float32), gt.astype(np.float32)


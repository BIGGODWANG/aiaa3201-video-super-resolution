from __future__ import annotations

import cv2
import numpy as np


def resize_sequence(frames: np.ndarray, scale: int, interpolation: int) -> np.ndarray:
    height, width = frames.shape[1:3]
    output = np.empty(
        (len(frames), height * scale, width * scale, 3), dtype=np.float32
    )
    for index, frame in enumerate(frames):
        output[index] = cv2.resize(
            frame, (width * scale, height * scale), interpolation=interpolation
        )
    return output


def bicubic(frames: np.ndarray, scale: int) -> np.ndarray:
    return resize_sequence(frames, scale, cv2.INTER_CUBIC)


def lanczos(frames: np.ndarray, scale: int) -> np.ndarray:
    return resize_sequence(frames, scale, cv2.INTER_LANCZOS4)


def _warp_neighbor(reference: np.ndarray, neighbor: np.ndarray) -> np.ndarray:
    ref_gray = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY)
    neighbor_gray = cv2.cvtColor(neighbor, cv2.COLOR_RGB2GRAY)
    flow = cv2.calcOpticalFlowFarneback(
        ref_gray,
        neighbor_gray,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )
    height, width = ref_gray.shape
    grid_x, grid_y = np.meshgrid(np.arange(width), np.arange(height))
    map_x = (grid_x.astype(np.float32) + flow[..., 0]).astype(np.float32)
    map_y = (grid_y.astype(np.float32) + flow[..., 1]).astype(np.float32)
    return cv2.remap(
        neighbor,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT101,
    )


def _unsharp(image: np.ndarray, amount: float) -> np.ndarray:
    if amount <= 0:
        return image
    blurred = cv2.GaussianBlur(image, (0, 0), 1.0)
    return np.clip(image + amount * (image - blurred), 0.0, 1.0)


def temporal_average(
    frames: np.ndarray,
    scale: int,
    radius: int = 1,
    align: bool = True,
    unsharp_amount: float = 0.15,
) -> np.ndarray:
    upscaled = bicubic(frames, scale)
    output = np.empty_like(upscaled)
    for index, reference in enumerate(upscaled):
        weighted = reference.copy()
        weight_sum = 1.0
        start = max(0, index - radius)
        stop = min(len(upscaled), index + radius + 1)
        for neighbor_index in range(start, stop):
            if neighbor_index == index:
                continue
            weight = 1.0 / (1.0 + abs(neighbor_index - index))
            neighbor = upscaled[neighbor_index]
            if align:
                neighbor = _warp_neighbor(reference, neighbor)
            weighted += weight * neighbor
            weight_sum += weight
        output[index] = _unsharp(weighted / weight_sum, unsharp_amount)
    return output


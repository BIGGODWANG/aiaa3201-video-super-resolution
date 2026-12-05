from __future__ import annotations

from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def list_frames(directory: str | Path) -> list[Path]:
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"Frame directory does not exist: {root}")
    paths = sorted(p for p in root.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        raise ValueError(f"No supported image frames found in {root}")
    return paths


def read_rgb(path: str | Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def write_rgb(path: str | Path, image: np.ndarray) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(image, 0.0, 1.0)
    bgr = cv2.cvtColor((clipped * 255.0 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(target), bgr):
        raise OSError(f"Unable to write image: {target}")


def load_sequence(directory: str | Path) -> np.ndarray:
    frames = [read_rgb(path) for path in list_frames(directory)]
    first_shape = frames[0].shape
    if any(frame.shape != first_shape for frame in frames):
        raise ValueError("All frames in a sequence must have identical dimensions")
    return np.stack(frames, axis=0)


def write_sequence(directory: str | Path, frames: np.ndarray) -> None:
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(frames):
        write_rgb(root / f"{index:08d}.png", frame)


def write_video(path: str | Path, frames: Iterable[np.ndarray], fps: float = 24.0) -> None:
    frame_list = list(frames)
    if not frame_list:
        raise ValueError("Cannot write an empty video")
    height, width = frame_list[0].shape[:2]
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        raise OSError(f"Unable to create video: {target}")
    try:
        for frame in frame_list:
            if frame.shape[:2] != (height, width):
                raise ValueError("All video frames must have identical dimensions")
            clipped = np.clip(frame, 0.0, 1.0)
            bgr = cv2.cvtColor(
                (clipped * 255.0 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR
            )
            writer.write(bgr)
    finally:
        writer.release()


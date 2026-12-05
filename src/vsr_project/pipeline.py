from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch

from .baselines import bicubic, lanczos, temporal_average
from .degradation import synthetic_lr
from .io import load_sequence, write_sequence, write_video
from .metrics import evaluate_sequence
from .models import infer_sequence, load_compact_edsr


def select_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but the installed PyTorch build has no CUDA support")
    return device


def run_part1(
    input_dir: str | Path,
    output_dir: str | Path,
    scale: int,
    input_is_hr: bool,
    edsr_checkpoint: str | Path | None = None,
    device_name: str = "auto",
    fps: float = 24.0,
) -> dict[str, dict[str, float]]:
    source = load_sequence(input_dir)
    if input_is_hr:
        lr, gt = synthetic_lr(source, scale)
    else:
        lr, gt = source, None

    methods: dict[str, np.ndarray] = {
        "bicubic": bicubic(lr, scale),
        "lanczos": lanczos(lr, scale),
        "temporal_aligned": temporal_average(lr, scale, align=True),
    }
    if edsr_checkpoint is not None:
        device = select_device(device_name)
        model = load_compact_edsr(edsr_checkpoint, scale, device)
        methods["compact_edsr"] = infer_sequence(model, lr, device)

    root = Path(output_dir)
    write_sequence(root / "input_lr", lr)
    if gt is not None:
        write_sequence(root / "gt", gt)

    metrics: dict[str, dict[str, float]] = {}
    for name, frames in methods.items():
        write_sequence(root / name / "frames", frames)
        write_video(root / name / f"{name}.mp4", frames, fps=fps)
        if gt is not None:
            metrics[name] = evaluate_sequence(frames, gt)

    if metrics:
        with (root / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["method", "frames", "psnr", "ssim"])
            writer.writeheader()
            for name, values in metrics.items():
                writer.writerow({"method": name, **values})
    return metrics


from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from vsr_project.fusion import adaptive_fusion
from vsr_project.io import load_sequence, write_sequence, write_video
from vsr_project.metrics import evaluate_sequence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fuse stable and perceptual VSR outputs")
    parser.add_argument("--stable", type=Path, required=True)
    parser.add_argument("--perceptual", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gt", type=Path)
    parser.add_argument("--max-weight", type=float, default=0.35)
    parser.add_argument("--fps", type=float, default=24.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stable = load_sequence(args.stable)
    perceptual = load_sequence(args.perceptual)
    fused, masks = adaptive_fusion(stable, perceptual, max_weight=args.max_weight)
    write_sequence(args.output / "frames", fused)
    mask_rgb = np.repeat((masks / max(args.max_weight, 1e-8))[..., None], 3, axis=3)
    write_sequence(args.output / "masks", mask_rgb)
    write_video(args.output / "adaptive_hybrid.mp4", fused, fps=args.fps)
    if args.gt:
        gt = load_sequence(args.gt)
        values = evaluate_sequence(fused, gt)
        with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["method", "frames", "psnr", "ssim"])
            writer.writeheader()
            writer.writerow({"method": "adaptive_hybrid", **values})
        print(f"adaptive_hybrid PSNR={values['psnr']:.4f} SSIM={values['ssim']:.6f}")


if __name__ == "__main__":
    main()


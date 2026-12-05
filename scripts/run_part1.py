from __future__ import annotations

import argparse
from pathlib import Path

from vsr_project.pipeline import run_part1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Part 1 VSR baselines")
    parser.add_argument("--input", type=Path, required=True, help="Ordered LR or HR frame directory")
    parser.add_argument("--output", type=Path, required=True, help="Result directory")
    parser.add_argument("--scale", type=int, default=4, choices=[2, 4])
    parser.add_argument("--input-is-hr", action="store_true", help="Create synthetic LR from HR input")
    parser.add_argument("--edsr-checkpoint", type=Path)
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    parser.add_argument("--fps", type=float, default=24.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = run_part1(
        input_dir=args.input,
        output_dir=args.output,
        scale=args.scale,
        input_is_hr=args.input_is_hr,
        edsr_checkpoint=args.edsr_checkpoint,
        device_name=args.device,
        fps=args.fps,
    )
    if metrics:
        for method, values in metrics.items():
            print(f"{method:18s} PSNR={values['psnr']:.4f} SSIM={values['ssim']:.6f}")
    else:
        print("Completed inference without paired ground truth; no fidelity metrics were computed.")


if __name__ == "__main__":
    main()


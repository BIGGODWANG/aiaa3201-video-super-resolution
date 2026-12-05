from __future__ import annotations

import argparse
import csv
from pathlib import Path

from vsr_project.io import load_sequence, write_sequence, write_video
from vsr_project.metrics import evaluate_sequence
from vsr_project.pipeline import select_device
from vsr_project.tecogan import infer_tecogan, load_tecogan


def main() -> None:
    parser = argparse.ArgumentParser(description="Run official-pretrained TecoGAN x4")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--warmup-frames", type=int, default=5)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--fp32", action="store_true")
    args = parser.parse_args()

    device = select_device(args.device)
    frames = load_sequence(args.input)
    if args.max_frames is not None:
        if args.max_frames < 1:
            raise ValueError("--max-frames must be positive")
        frames = frames[:args.max_frames]
    model = load_tecogan(args.checkpoint, device)
    output = infer_tecogan(
        model, frames, device, warmup_frames=args.warmup_frames, use_amp=not args.fp32
    )
    write_sequence(args.output / "frames", output)
    write_video(args.output / "tecogan.mp4", output, fps=args.fps)
    if args.ground_truth:
        target = load_sequence(args.ground_truth)[:len(output)]
        values = evaluate_sequence(output, target, crop=4)
        with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["method", *values])
            writer.writeheader()
            writer.writerow({"method": "tecogan", **values})
        print(f"tecogan PSNR={values['psnr']:.4f} SSIM={values['ssim']:.6f}")


if __name__ == "__main__":
    main()

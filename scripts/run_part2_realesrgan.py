from __future__ import annotations

import argparse
import csv
from pathlib import Path

from vsr_project.io import load_sequence, write_sequence, write_video
from vsr_project.metrics import evaluate_sequence
from vsr_project.pipeline import select_device
from vsr_project.realesrgan import infer_realesrgan, load_realesrgan


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run official-pretrained Real-ESRGAN x4")
    parser.add_argument("--input", type=Path, required=True, help="LR frame directory")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gt", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--tile-overlap", type=int, default=16)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--fp32", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    frames = load_sequence(args.input)
    model = load_realesrgan(args.checkpoint, device)
    output = infer_realesrgan(
        model,
        frames,
        device,
        scale=4,
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap,
        use_amp=not args.fp32,
    )
    write_sequence(args.output / "frames", output)
    write_video(args.output / "realesrgan.mp4", output, fps=args.fps)
    if args.gt:
        values = evaluate_sequence(output, load_sequence(args.gt))
        with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["method", "frames", "psnr", "ssim"])
            writer.writeheader()
            writer.writerow({"method": "realesrgan", **values})
        print(f"realesrgan PSNR={values['psnr']:.4f} SSIM={values['ssim']:.6f}")


if __name__ == "__main__":
    main()


from __future__ import annotations

import argparse
import csv
from pathlib import Path

from vsr_project.edvr import infer_edvr, load_edvr
from vsr_project.io import load_sequence, write_sequence, write_video
from vsr_project.metrics import evaluate_sequence
from vsr_project.pipeline import select_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Run official-pretrained EDVR-M x4")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--gt", type=Path)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/edvrm_x4_8x4_600k_reds_20210625-e29b71b5.pth"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--fp32", action="store_true")
    args = parser.parse_args()

    device = select_device(args.device)
    frames = load_sequence(args.input)
    model = load_edvr(args.checkpoint, device)
    output = infer_edvr(
        model, frames, device, batch_size=args.batch_size, use_amp=not args.fp32
    )
    write_sequence(args.output / "frames", output)
    write_video(args.output / "edvr.mp4", output, fps=args.fps)
    if args.gt:
        values = evaluate_sequence(output, load_sequence(args.gt))
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["method", "frames", "psnr", "ssim"])
            writer.writeheader()
            writer.writerow({"method": "edvr", **values})
        print(f"edvr PSNR={values['psnr']:.4f} SSIM={values['ssim']:.6f}")


if __name__ == "__main__":
    main()

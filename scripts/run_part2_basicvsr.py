from __future__ import annotations

import argparse
import csv
from pathlib import Path

from vsr_project.basicvsr import infer_basicvsr, load_basicvsr
from vsr_project.io import load_sequence, write_sequence, write_video
from vsr_project.metrics import evaluate_sequence
from vsr_project.pipeline import select_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run official-pretrained BasicVSR x4")
    parser.add_argument("--input", type=Path, required=True, help="LR frame directory")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gt", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--chunk-frames", type=int, default=20)
    parser.add_argument("--overlap", type=int, default=2)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--fp32", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    frames = load_sequence(args.input)
    model = load_basicvsr(args.checkpoint, device)
    output = infer_basicvsr(
        model,
        frames,
        device,
        chunk_frames=args.chunk_frames,
        overlap=args.overlap,
        use_amp=not args.fp32,
    )
    write_sequence(args.output / "frames", output)
    write_video(args.output / "basicvsr.mp4", output, fps=args.fps)
    if args.gt:
        values = evaluate_sequence(output, load_sequence(args.gt))
        with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["method", "frames", "psnr", "ssim"])
            writer.writeheader()
            writer.writerow({"method": "basicvsr", **values})
        print(f"basicvsr PSNR={values['psnr']:.4f} SSIM={values['ssim']:.6f}")


if __name__ == "__main__":
    main()


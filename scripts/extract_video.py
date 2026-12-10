from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from vsr_project.io import write_rgb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract ordered RGB frames from a video")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-width", type=int, help="Resize wider source frames for bounded-memory unpaired inference")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.start < 0 or args.stride < 1:
        raise ValueError("--start must be non-negative and --stride must be positive")
    if args.max_width is not None and args.max_width < 2:
        raise ValueError("--max-width must be at least 2")
    capture = cv2.VideoCapture(str(args.input))
    if not capture.isOpened():
        raise ValueError(f"Unable to open video: {args.input}")
    args.output.mkdir(parents=True, exist_ok=True)
    source_index = 0
    output_index = 0
    try:
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            if source_index >= args.start and (source_index - args.start) % args.stride == 0:
                if args.max_width and bgr.shape[1] > args.max_width:
                    width = args.max_width
                    height = max(2, round(bgr.shape[0] * width / bgr.shape[1] / 2) * 2)
                    bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                write_rgb(args.output / f"{output_index:08d}.png", rgb)
                output_index += 1
                if args.max_frames is not None and output_index >= args.max_frames:
                    break
            source_index += 1
    finally:
        capture.release()
    if output_index == 0:
        raise ValueError("No frames were extracted")
    print(f"Extracted {output_index} frames to {args.output}")


if __name__ == "__main__":
    main()

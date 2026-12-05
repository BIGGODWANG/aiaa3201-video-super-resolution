from __future__ import annotations

import argparse
import csv
from pathlib import Path

from vsr_project.io import load_sequence
from vsr_project.metrics import evaluate_sequence
from vsr_project.perceptual_metrics import compute_fid, compute_lpips_metrics
from vsr_project.pipeline import select_device


def method_spec(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Expected NAME=FRAME_DIRECTORY")
    name, path = value.split("=", 1)
    if not name or not path:
        raise argparse.ArgumentTypeError("Expected NAME=FRAME_DIRECTORY")
    return name, Path(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate all VSR methods on paired frames")
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--method", type=method_spec, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--skip-fid", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    target = load_sequence(args.gt)
    rows: list[dict[str, object]] = []
    for name, directory in args.method:
        prediction = load_sequence(directory)
        values = evaluate_sequence(prediction, target)
        values.update(
            compute_lpips_metrics(
                prediction, target, device=device, batch_size=args.batch_size
            )
        )
        if not args.skip_fid:
            values["fid"] = compute_fid(
                prediction, target, device=device, batch_size=args.batch_size
            )
        rows.append({"method": name, **values})
        summary = " ".join(
            f"{key}={value:.6f}" for key, value in values.items() if key != "frames"
        )
        print(f"{name}: {summary}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["method", "frames", "psnr", "ssim", "lpips", "tlpips_pred", "tlpips_gt", "tlpips_error"]
    if not args.skip_fid:
        fieldnames.append("fid")
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()


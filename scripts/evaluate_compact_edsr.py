from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("MPLCONFIGDIR", str(Path("tmp/matplotlib").resolve()))

from vsr_project.io import load_sequence, write_sequence, write_video
from vsr_project.metrics import crop_border, evaluate_sequence
from vsr_project.models import infer_sequence, load_compact_edsr
from vsr_project.perceptual_metrics import FIDEvaluator, LPIPSEvaluator, compute_lpips_metrics
from vsr_project.pipeline import select_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained compact EDSR inside an existing REDS4 benchmark"
    )
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--crop-border", type=int, default=4)
    parser.add_argument("--color-space", choices=["rgb", "y"], default="rgb")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--no-video", action="store_true")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in fieldnames} for row in rows)


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    model = load_compact_edsr(args.checkpoint, scale=4, device=device)
    lpips = LPIPSEvaluator(device)
    fid = FIDEvaluator(device)
    sequence_root = args.benchmark / "sequences"
    sequences = sorted(path for path in sequence_root.iterdir() if path.is_dir())
    if not sequences:
        raise ValueError(f"No benchmark sequences found under {sequence_root}")

    new_rows: list[dict[str, object]] = []
    for sequence in sequences:
        print(f"[{sequence.name}]", flush=True)
        lr = load_sequence(sequence / "input_lr")
        gt = load_sequence(sequence / "gt")
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        prediction = infer_sequence(model, lr, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
        else:
            peak_vram_mb = 0.0
        runtime = time.perf_counter() - start

        output = sequence / "compact_edsr"
        write_sequence(output / "frames", prediction)
        if not args.no_video:
            write_video(output / "compact_edsr.mp4", prediction, fps=args.fps)

        values = evaluate_sequence(
            prediction, gt, crop=args.crop_border, color_space=args.color_space
        )
        cropped_prediction = crop_border(prediction, args.crop_border)
        cropped_gt = crop_border(gt, args.crop_border)
        values.update(
            compute_lpips_metrics(
                cropped_prediction,
                cropped_gt,
                device=device,
                batch_size=args.batch_size,
                evaluator=lpips,
            )
        )
        fid.update(cropped_prediction, cropped_gt, batch_size=args.batch_size)
        row: dict[str, object] = {
            "sequence": sequence.name,
            "method": "compact_edsr",
            **values,
            "runtime_seconds": runtime,
            "seconds_per_frame": runtime / len(prediction),
            "peak_vram_mb": peak_vram_mb,
        }
        new_rows.append(row)
        print(
            f"  PSNR={values['psnr']:.3f} SSIM={values['ssim']:.4f} "
            f"LPIPS={values['lpips']:.4f}",
            flush=True,
        )
        del lr, gt, prediction, cropped_prediction, cropped_gt

    fid_value = fid.compute()
    total_frames = sum(float(row["frames"]) for row in new_rows)
    weights = [float(row["frames"]) for row in new_rows]
    aggregate: dict[str, object] = {
        "sequence": "ALL",
        "method": "compact_edsr",
        "frames": int(total_frames),
        "fid": fid_value,
    }
    for key in (
        "psnr",
        "ssim",
        "lpips",
        "tlpips_pred",
        "tlpips_gt",
        "tlpips_error",
        "seconds_per_frame",
    ):
        aggregate[key] = float(
            np.average([float(row[key]) for row in new_rows], weights=weights)
        )
    aggregate["peak_vram_mb"] = max(float(row["peak_vram_mb"]) for row in new_rows)

    per_path = args.benchmark / "metrics_per_sequence.csv"
    per_rows: list[dict[str, object]] = [
        row for row in read_csv(per_path) if row["method"] != "compact_edsr"
    ]
    per_rows.extend(new_rows)
    per_fields = [
        "sequence", "method", "frames", "psnr", "ssim", "lpips",
        "tlpips_pred", "tlpips_gt", "tlpips_error", "runtime_seconds",
        "seconds_per_frame", "peak_vram_mb",
    ]
    write_csv(per_path, per_rows, per_fields)

    aggregate_path = args.benchmark / "metrics_aggregate.csv"
    aggregate_rows: list[dict[str, object]] = [
        row for row in read_csv(aggregate_path) if row["method"] != "compact_edsr"
    ]
    # Keep the compact model beside the other Part 1 methods in the table.
    insert_at = next(
        (index for index, row in enumerate(aggregate_rows) if row["method"] == "basicvsr"),
        len(aggregate_rows),
    )
    aggregate_rows.insert(insert_at, aggregate)
    aggregate_fields = [
        "sequence", "method", "frames", "psnr", "ssim", "lpips",
        "tlpips_pred", "tlpips_gt", "tlpips_error", "seconds_per_frame",
        "peak_vram_mb", "fid",
    ]
    write_csv(aggregate_path, aggregate_rows, aggregate_fields)
    print(f"compact_edsr FID={fid_value:.4f}", flush=True)
    print(f"Updated {per_path} and {aggregate_path}", flush=True)


if __name__ == "__main__":
    main()

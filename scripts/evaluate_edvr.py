from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from vsr_project.edvr import infer_edvr, load_edvr
from vsr_project.io import load_sequence, write_sequence, write_video
from vsr_project.metrics import crop_border, evaluate_sequence
from vsr_project.perceptual_metrics import FIDEvaluator, LPIPSEvaluator, compute_lpips_metrics
from vsr_project.pipeline import select_device


FIELDS_PER_SEQUENCE = [
    "sequence", "method", "frames", "psnr", "ssim", "lpips",
    "tlpips_pred", "tlpips_gt", "tlpips_error", "runtime_seconds",
    "seconds_per_frame", "peak_vram_mb",
]
FIELDS_AGGREGATE = [
    "sequence", "method", "frames", "psnr", "ssim", "lpips",
    "tlpips_pred", "tlpips_gt", "tlpips_error", "seconds_per_frame",
    "peak_vram_mb", "fid",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in fields} for row in rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate official EDVR-M inside an existing paired benchmark"
    )
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/edvrm_x4_8x4_600k_reds_20210625-e29b71b5.pth"),
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--metric-batch-size", type=int, default=2)
    parser.add_argument("--crop-border", type=int, default=4)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--reuse-existing", action="store_true")
    args = parser.parse_args()

    device = select_device(args.device)
    model = None if args.reuse_existing else load_edvr(args.checkpoint, device)
    lpips = LPIPSEvaluator(device)
    fid = FIDEvaluator(device)
    sequences = sorted(
        path for path in (args.benchmark / "sequences").iterdir() if path.is_dir()
    )
    if not sequences:
        raise ValueError("Benchmark contains no sequences")

    rows: list[dict[str, object]] = []
    for sequence in sequences:
        print(f"[{sequence.name}]", flush=True)
        lr = load_sequence(sequence / "input_lr")
        gt = load_sequence(sequence / "gt")
        frame_dir = sequence / "edvr" / "frames"
        if args.reuse_existing:
            prediction = load_sequence(frame_dir)
            runtime = float("nan")
            peak_mb = float("nan")
        else:
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            prediction = infer_edvr(
                model,
                lr,
                device,
                batch_size=args.batch_size,
                use_amp=not args.fp32,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
            else:
                peak_mb = 0.0
            runtime = time.perf_counter() - start
            write_sequence(frame_dir, prediction)
            if not args.no_video:
                write_video(sequence / "edvr" / "edvr.mp4", prediction, fps=args.fps)

        values = evaluate_sequence(prediction, gt, crop=args.crop_border)
        cropped_prediction = crop_border(prediction, args.crop_border)
        cropped_gt = crop_border(gt, args.crop_border)
        values.update(
            compute_lpips_metrics(
                cropped_prediction,
                cropped_gt,
                device=device,
                batch_size=args.metric_batch_size,
                evaluator=lpips,
            )
        )
        fid.update(cropped_prediction, cropped_gt, batch_size=args.metric_batch_size)
        rows.append(
            {
                "sequence": sequence.name,
                "method": "edvr",
                **values,
                "runtime_seconds": runtime,
                "seconds_per_frame": runtime / len(prediction),
                "peak_vram_mb": peak_mb,
            }
        )
        print(
            f"  PSNR={values['psnr']:.3f} SSIM={values['ssim']:.4f} "
            f"LPIPS={values['lpips']:.4f} tLPIPS-error={values['tlpips_error']:.4f} "
            f"time={runtime:.1f}s",
            flush=True,
        )

    weights = np.asarray([float(row["frames"]) for row in rows])
    aggregate: dict[str, object] = {
        "sequence": "ALL",
        "method": "edvr",
        "frames": int(weights.sum()),
        "fid": fid.compute(),
    }
    for key in (
        "psnr", "ssim", "lpips", "tlpips_pred", "tlpips_gt",
        "tlpips_error", "seconds_per_frame",
    ):
        aggregate[key] = float(
            np.average([float(row[key]) for row in rows], weights=weights)
        )
    aggregate["peak_vram_mb"] = float(
        np.nanmax([float(row["peak_vram_mb"]) for row in rows])
    )

    per_path = args.benchmark / "metrics_per_sequence.csv"
    per_rows: list[dict[str, object]] = [
        row for row in read_csv(per_path) if row["method"] != "edvr"
    ]
    per_rows.extend(rows)
    write_csv(per_path, per_rows, FIELDS_PER_SEQUENCE)

    aggregate_path = args.benchmark / "metrics_aggregate.csv"
    aggregate_rows: list[dict[str, object]] = [
        row for row in read_csv(aggregate_path) if row["method"] != "edvr"
    ]
    insert_at = next(
        (
            index
            for index, row in enumerate(aggregate_rows)
            if row["method"] == "basicvsr"
        ),
        len(aggregate_rows),
    )
    aggregate_rows.insert(insert_at, aggregate)
    write_csv(aggregate_path, aggregate_rows, FIELDS_AGGREGATE)
    print(f"Aggregate: {aggregate}", flush=True)


if __name__ == "__main__":
    main()

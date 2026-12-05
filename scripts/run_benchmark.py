from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from vsr_project.baselines import bicubic, lanczos, temporal_average
from vsr_project.basicvsr import infer_basicvsr, load_basicvsr
from vsr_project.degradation import synthetic_lr
from vsr_project.fusion import adaptive_fusion
from vsr_project.io import IMAGE_EXTENSIONS, load_sequence, write_sequence, write_video
from vsr_project.metrics import crop_border, evaluate_sequence
from vsr_project.perceptual_metrics import FIDEvaluator, LPIPSEvaluator, compute_lpips_metrics
from vsr_project.pipeline import select_device
from vsr_project.realesrgan import infer_realesrgan, load_realesrgan


METHODS = (
    "bicubic",
    "lanczos",
    "temporal_aligned",
    "basicvsr",
    "realesrgan",
    "adaptive_hybrid",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the complete x4 VSR benchmark over one or more paired sequences"
    )
    parser.add_argument("--gt-root", type=Path, required=True)
    parser.add_argument(
        "--lr-root",
        type=Path,
        help="Optional matching LR root. If omitted, LR is generated from each GT sequence.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--basicvsr-checkpoint",
        type=Path,
        default=Path("checkpoints/basicvsr_reds4_20120409-0e599677.pth"),
    )
    parser.add_argument(
        "--realesrgan-checkpoint",
        type=Path,
        default=Path("checkpoints/RealESRGAN_x4plus.pth"),
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--crop-border", type=int, default=4)
    parser.add_argument("--color-space", choices=["rgb", "y"], default="rgb")
    parser.add_argument("--chunk-frames", type=int, default=20)
    parser.add_argument("--overlap", type=int, default=2)
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--tile-overlap", type=int, default=16)
    parser.add_argument("--max-weight", type=float, default=0.35)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--skip-lpips", action="store_true")
    parser.add_argument(
        "--compute-fid",
        action="store_true",
        help="Compute dataset-level FID after inference; use enough frames for a meaningful value.",
    )
    parser.add_argument("--no-videos", action="store_true")
    return parser.parse_args()


def contains_images(directory: Path) -> bool:
    return directory.is_dir() and any(
        path.suffix.lower() in IMAGE_EXTENSIONS for path in directory.iterdir()
    )


def discover_sequences(root: Path) -> list[tuple[str, Path]]:
    if contains_images(root):
        return [(root.name, root)]
    sequences = [(path.name, path) for path in sorted(root.iterdir()) if contains_images(path)]
    if not sequences:
        raise ValueError(f"No frame sequences found directly under {root}")
    return sequences


def timed_call(function, device: torch.device):
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    result = function()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
    else:
        peak_mb = 0.0
    return result, time.perf_counter() - start, peak_mb


def validate_pair(lr: np.ndarray, gt: np.ndarray, scale: int = 4) -> None:
    if len(lr) != len(gt):
        raise ValueError(f"LR/GT frame count mismatch: {len(lr)} != {len(gt)}")
    expected = (lr.shape[1] * scale, lr.shape[2] * scale)
    if gt.shape[1:3] != expected:
        raise ValueError(f"Expected GT spatial size {expected}, got {gt.shape[1:3]}")


def environment_manifest(device: torch.device, args: argparse.Namespace) -> dict[str, object]:
    return {
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "protocol": {
            "scale": 4,
            "crop_border": args.crop_border,
            "color_space": args.color_space,
            "lpips_network": None if args.skip_lpips else "alex",
            "fid": args.compute_fid,
            "amp": not args.fp32,
            "max_frames_per_sequence": args.max_frames,
        },
        "checkpoints": {
            "basicvsr": str(args.basicvsr_checkpoint),
            "realesrgan": str(args.realesrgan_checkpoint),
        },
    }


def aggregate_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    aggregates: list[dict[str, object]] = []
    metric_keys = [
        "psnr",
        "ssim",
        "lpips",
        "tlpips_pred",
        "tlpips_gt",
        "tlpips_error",
        "seconds_per_frame",
        "peak_vram_mb",
    ]
    for method in METHODS:
        selected = [row for row in rows if row["method"] == method]
        if not selected:
            continue
        total_frames = sum(float(row["frames"]) for row in selected)
        aggregate: dict[str, object] = {
            "sequence": "ALL",
            "method": method,
            "frames": int(total_frames),
        }
        for key in metric_keys:
            values = [float(row[key]) for row in selected if key in row]
            weights = [
                float(row["frames"]) for row in selected if key in row
            ]
            if values:
                aggregate[key] = (
                    float(max(values))
                    if key == "peak_vram_mb"
                    else float(np.average(values, weights=weights))
                )
        aggregates.append(aggregate)
    return aggregates


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    preferred = [
        "sequence",
        "method",
        "frames",
        "psnr",
        "ssim",
        "lpips",
        "tlpips_pred",
        "tlpips_gt",
        "tlpips_error",
        "fid",
        "runtime_seconds",
        "seconds_per_frame",
        "peak_vram_mb",
    ]
    keys = {key for row in rows for key in row}
    fieldnames = [key for key in preferred if key in keys]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in fieldnames} for row in rows)


def main() -> None:
    args = parse_args()
    if args.max_frames is not None and args.max_frames < 2:
        raise ValueError("--max-frames must be at least 2 for temporal evaluation")
    device = select_device(args.device)
    sequences = discover_sequences(args.gt_root)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "environment.json").write_text(
        json.dumps(environment_manifest(device, args), indent=2), encoding="utf-8"
    )

    print(f"Loading BasicVSR on {device} ...")
    basicvsr = load_basicvsr(args.basicvsr_checkpoint, device)
    print("Loading Real-ESRGAN ...")
    realesrgan = load_realesrgan(args.realesrgan_checkpoint, device)
    lpips_evaluator = None if args.skip_lpips else LPIPSEvaluator(device)

    rows: list[dict[str, object]] = []
    for sequence_name, gt_dir in sequences:
        print(f"\n[{sequence_name}] loading frames")
        gt = load_sequence(gt_dir)
        if args.lr_root is None:
            lr, gt = synthetic_lr(gt, 4)
        else:
            lr_dir = args.lr_root if contains_images(args.lr_root) else args.lr_root / sequence_name
            lr = load_sequence(lr_dir)
        if args.max_frames is not None:
            lr = lr[: args.max_frames]
            gt = gt[: args.max_frames]
        validate_pair(lr, gt)

        sequence_root = args.output / "sequences" / sequence_name
        write_sequence(sequence_root / "input_lr", lr)
        write_sequence(sequence_root / "gt", gt)

        cpu_device = torch.device("cpu")
        evaluation_gt = crop_border(gt, args.crop_border)

        def record_method(
            method: str, prediction: np.ndarray, runtime: float, peak_mb: float
        ) -> None:
            method_dir = sequence_root / method
            write_sequence(method_dir / "frames", prediction)
            if not args.no_videos:
                write_video(method_dir / f"{method}.mp4", prediction, fps=args.fps)
            values: dict[str, float] = evaluate_sequence(
                prediction,
                gt,
                crop=args.crop_border,
                color_space=args.color_space,
            )
            if lpips_evaluator is not None:
                values.update(
                    compute_lpips_metrics(
                        crop_border(prediction, args.crop_border),
                        evaluation_gt,
                        device=device,
                        batch_size=args.batch_size,
                        evaluator=lpips_evaluator,
                    )
                )
            rows.append(
                {
                    "sequence": sequence_name,
                    "method": method,
                    **values,
                    "runtime_seconds": runtime,
                    "seconds_per_frame": runtime / len(gt),
                    "peak_vram_mb": peak_mb,
                }
            )
            print(
                f"  {method:18s} PSNR={values['psnr']:.3f} "
                f"SSIM={values['ssim']:.5f} time={runtime:.2f}s"
            )

        for name, function in (
            ("bicubic", lambda: bicubic(lr, 4)),
            ("lanczos", lambda: lanczos(lr, 4)),
            ("temporal_aligned", lambda: temporal_average(lr, 4, align=True)),
        ):
            output, runtime, peak = timed_call(function, cpu_device)
            record_method(name, output, runtime, peak)
            del output

        stable, basic_runtime, basic_peak = timed_call(
            lambda: infer_basicvsr(
                basicvsr,
                lr,
                device,
                chunk_frames=args.chunk_frames,
                overlap=args.overlap,
                use_amp=not args.fp32,
            ),
            device,
        )
        record_method("basicvsr", stable, basic_runtime, basic_peak)

        perceptual, perceptual_runtime, perceptual_peak = timed_call(
            lambda: infer_realesrgan(
                realesrgan,
                lr,
                device,
                scale=4,
                tile_size=args.tile_size,
                tile_overlap=args.tile_overlap,
                use_amp=not args.fp32,
            ),
            device,
        )
        record_method("realesrgan", perceptual, perceptual_runtime, perceptual_peak)

        fusion_result, fusion_runtime, _ = timed_call(
            lambda: adaptive_fusion(stable, perceptual, max_weight=args.max_weight),
            cpu_device,
        )
        fused, _ = fusion_result
        # The hybrid requires both neural experts plus CPU fusion at deployment.
        record_method(
            "adaptive_hybrid",
            fused,
            basic_runtime + perceptual_runtime + fusion_runtime,
            max(basic_peak, perceptual_peak),
        )
        del stable, perceptual, fused, fusion_result, gt, lr, evaluation_gt

    aggregates = aggregate_rows(rows)
    if args.compute_fid:
        print("\nComputing dataset-level FID in a memory-bounded post-pass ...")
        for aggregate in aggregates:
            method = str(aggregate["method"])
            evaluator = FIDEvaluator(device)
            for sequence_name, _ in sequences:
                sequence_root = args.output / "sequences" / sequence_name
                prediction = crop_border(
                    load_sequence(sequence_root / method / "frames"), args.crop_border
                )
                target = crop_border(
                    load_sequence(sequence_root / "gt"), args.crop_border
                )
                evaluator.update(prediction, target, batch_size=args.batch_size)
                del prediction, target
            aggregate["fid"] = evaluator.compute()
            print(f"  {method:18s} FID={aggregate['fid']:.3f}")
    write_csv(args.output / "metrics_per_sequence.csv", rows)
    write_csv(args.output / "metrics_aggregate.csv", aggregates)
    print(f"\nSaved benchmark to {args.output}")


if __name__ == "__main__":
    main()

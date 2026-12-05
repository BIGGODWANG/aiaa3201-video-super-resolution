from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from run_ablation import CONFIGURATIONS
from vsr_project.fusion import adaptive_fusion
from vsr_project.io import load_sequence
from vsr_project.metrics import crop_border, evaluate_sequence
from vsr_project.perceptual_metrics import LPIPSEvaluator
from vsr_project.pipeline import select_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Part 3 fusion ablations across a saved benchmark"
    )
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--perceptual-method", default="realesrgan")
    parser.add_argument("--crop-border", type=int, default=4)
    parser.add_argument("--color-space", choices=["rgb", "y"], default="rgb")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--skip-lpips", action="store_true")
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    sequence_root = args.benchmark / "sequences"
    sequences = sorted(path for path in sequence_root.iterdir() if path.is_dir())
    if not sequences:
        raise ValueError(f"No benchmark sequences found under {sequence_root}")
    device = select_device(args.device)
    lpips_evaluator = None if args.skip_lpips else LPIPSEvaluator(device)
    rows: list[dict[str, object]] = []

    for sequence in sequences:
        print(f"[{sequence.name}]")
        stable = load_sequence(sequence / "basicvsr" / "frames")
        perceptual = load_sequence(sequence / args.perceptual_method / "frames")
        gt = load_sequence(sequence / "gt")
        cropped_gt = crop_border(gt, args.crop_border)
        gt_temporal = None
        if lpips_evaluator is not None and len(cropped_gt) > 1:
            # The target sequence is identical for every fusion configuration.
            # Computing its temporal distances once avoids eight redundant
            # full-resolution LPIPS passes per REDS4 sequence.
            gt_temporal = lpips_evaluator.pairwise(
                cropped_gt[1:], cropped_gt[:-1], batch_size=args.batch_size
            )
        for config in CONFIGURATIONS:
            fused, masks = adaptive_fusion(
                stable,
                perceptual,
                max_weight=config.max_weight,
                use_texture=config.use_texture,
                use_disagreement=config.use_disagreement,
                use_temporal=config.use_temporal,
            )
            values = evaluate_sequence(
                fused,
                gt,
                crop=args.crop_border,
                color_space=args.color_space,
            )
            if lpips_evaluator is not None:
                cropped_fused = crop_border(fused, args.crop_border)
                spatial = lpips_evaluator.pairwise(
                    cropped_fused, cropped_gt, batch_size=args.batch_size
                )
                pred_temporal = lpips_evaluator.pairwise(
                    cropped_fused[1:], cropped_fused[:-1],
                    batch_size=args.batch_size,
                )
                values.update(
                    {
                        "lpips": float(np.mean(spatial)),
                        "tlpips_pred": float(np.mean(pred_temporal)),
                        "tlpips_gt": float(np.mean(gt_temporal)),
                        "tlpips_error": float(
                            np.mean(np.abs(pred_temporal - gt_temporal))
                        ),
                    }
                )
            rows.append(
                {
                    "sequence": sequence.name,
                    "configuration": config.name,
                    "max_weight": config.max_weight,
                    "texture": config.use_texture,
                    "disagreement": config.use_disagreement,
                    "temporal": config.use_temporal,
                    "mean_perceptual_weight": float(np.mean(masks)),
                    **values,
                }
            )
            print(
                f"  {config.name:24s} PSNR={values['psnr']:.3f} "
                f"LPIPS={values.get('lpips', float('nan')):.4f}"
            )
            del fused, masks
        del stable, perceptual, gt, cropped_gt

    metric_keys = [
        "mean_perceptual_weight",
        "psnr",
        "ssim",
        "lpips",
        "tlpips_pred",
        "tlpips_gt",
        "tlpips_error",
    ]
    aggregates: list[dict[str, object]] = []
    for config in CONFIGURATIONS:
        selected = [row for row in rows if row["configuration"] == config.name]
        aggregate: dict[str, object] = {
            "configuration": config.name,
            "max_weight": config.max_weight,
            "texture": config.use_texture,
            "disagreement": config.use_disagreement,
            "temporal": config.use_temporal,
            "frames": int(sum(float(row["frames"]) for row in selected)),
        }
        weights = [float(row["frames"]) for row in selected]
        for key in metric_keys:
            if key in selected[0]:
                aggregate[key] = float(
                    np.average([float(row[key]) for row in selected], weights=weights)
                )
        aggregates.append(aggregate)

    write_csv(args.output / "ablation_per_sequence.csv", rows)
    write_csv(args.output / "ablation.csv", aggregates)
    print(f"Saved ablation tables to {args.output}")


if __name__ == "__main__":
    main()

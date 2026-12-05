from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from vsr_project.fusion import (
    adaptive_fusion,
    confidence_map_frame,
    frequency_residual_fusion_frame,
)
from vsr_project.io import load_sequence
from vsr_project.metrics import crop_border, evaluate_sequence
from vsr_project.perceptual_metrics import LPIPSEvaluator
from vsr_project.pipeline import select_device


CANDIDATES = (
    "rgb_uniform_a002",
    "rgb_uniform_a005",
    "adaptive_w035",
    "freq_gated_a020",
)


def fuse(name: str, stable: np.ndarray, perceptual: np.ndarray) -> tuple[np.ndarray, float]:
    if name.startswith("rgb_uniform"):
        alpha = 0.02 if name.endswith("a002") else 0.05
        return np.clip(stable * (1.0 - alpha) + perceptual * alpha, 0.0, 1.0), alpha
    if name == "adaptive_w035":
        result, masks = adaptive_fusion(stable, perceptual, max_weight=0.35)
        return result, float(np.mean(masks))
    if name == "freq_gated_a020":
        result = np.empty_like(stable)
        previous_luma = None
        weights: list[float] = []
        for index in range(len(stable)):
            gate, previous_luma = confidence_map_frame(
                stable[index], perceptual[index], previous_luma=previous_luma
            )
            result[index] = frequency_residual_fusion_frame(
                stable[index], perceptual[index], alpha=0.2, weight=gate, sigma=1.2
            )
            weights.append(float(np.mean(gate) * 0.2))
        return result, float(np.mean(weights))
    raise ValueError(name)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate selected BasicVSR/TecoGAN fusions")
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--crop-border", type=int, default=4)
    args = parser.parse_args()

    device = select_device(args.device)
    evaluator = LPIPSEvaluator(device)
    sequences = sorted(
        path for path in (args.benchmark / "sequences").iterdir() if path.is_dir()
    )
    rows: list[dict[str, object]] = []
    for sequence in sequences:
        stable = load_sequence(sequence / "basicvsr" / "frames")
        perceptual = load_sequence(sequence / "tecogan" / "frames")
        gt = load_sequence(sequence / "gt")
        cropped_gt = crop_border(gt, args.crop_border)
        gt_temporal = evaluator.pairwise(
            cropped_gt[1:], cropped_gt[:-1], batch_size=args.batch_size
        )
        for name in CANDIDATES:
            prediction, mean_weight = fuse(name, stable, perceptual)
            values = evaluate_sequence(prediction, gt, crop=args.crop_border)
            cropped = crop_border(prediction, args.crop_border)
            spatial = evaluator.pairwise(cropped, cropped_gt, batch_size=args.batch_size)
            temporal = evaluator.pairwise(
                cropped[1:], cropped[:-1], batch_size=args.batch_size
            )
            values.update(
                {
                    "lpips": float(np.mean(spatial)),
                    "tlpips_pred": float(np.mean(temporal)),
                    "tlpips_gt": float(np.mean(gt_temporal)),
                    "tlpips_error": float(np.mean(np.abs(temporal - gt_temporal))),
                }
            )
            rows.append(
                {
                    "sequence": sequence.name,
                    "method": name,
                    "mean_tecogan_weight": mean_weight,
                    **values,
                }
            )
            print(
                f"[{sequence.name}] {name:20s} PSNR={values['psnr']:.3f} "
                f"LPIPS={values['lpips']:.4f} tErr={values['tlpips_error']:.4f}",
                flush=True,
            )

    aggregate: list[dict[str, object]] = []
    for name in CANDIDATES:
        selected = [row for row in rows if row["method"] == name]
        weights = np.array([float(row["frames"]) for row in selected])
        result: dict[str, object] = {
            "method": name, "frames": int(weights.sum())
        }
        for key in (
            "mean_tecogan_weight", "psnr", "ssim", "lpips",
            "tlpips_pred", "tlpips_gt", "tlpips_error",
        ):
            result[key] = float(
                np.average([float(row[key]) for row in selected], weights=weights)
            )
        aggregate.append(result)
    write_csv(args.output / "metrics_per_sequence.csv", rows)
    write_csv(args.output / "metrics_aggregate.csv", aggregate)
    print("\nAggregate")
    for row in aggregate:
        print(row)


if __name__ == "__main__":
    main()

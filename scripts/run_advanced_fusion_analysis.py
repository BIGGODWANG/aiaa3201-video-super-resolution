from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from vsr_project.fusion import (
    confidence_map_frame,
    frequency_residual_fusion_frame,
    local_oracle_fusion_frame,
)
from vsr_project.io import list_frames, read_rgb, write_rgb
from vsr_project.metrics import crop_border, psnr, ssim


@dataclass(frozen=True)
class Variant:
    name: str
    alpha: float
    gated: bool


VARIANTS = [
    Variant("freq_uniform_a005", 0.05, False),
    Variant("freq_uniform_a010", 0.10, False),
    Variant("freq_uniform_a020", 0.20, False),
    Variant("freq_uniform_a035", 0.35, False),
    Variant("freq_gated_a010", 0.10, True),
    Variant("freq_gated_a020", 0.20, True),
    Variant("freq_gated_a035", 0.35, True),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Frequency fusion, oracle ceiling, and gate calibration analysis"
    )
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--perceptual-method", default="realesrgan")
    parser.add_argument("--crop-border", type=int, default=4)
    parser.add_argument("--patch-size", type=int, default=17)
    parser.add_argument("--sigma", type=float, default=1.2)
    parser.add_argument("--sample-stride", type=int, default=8)
    parser.add_argument("--max-frames", type=int)
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def safe_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = labels.astype(bool)
    positives = int(np.sum(labels))
    negatives = int(len(labels) - positives)
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
        start = end
    rank_sum = float(np.sum(ranks[labels]))
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def metric_row(
    sequence: str,
    method: str,
    frame_index: int,
    prediction: np.ndarray,
    target: np.ndarray,
    crop: int,
    previous_prediction: np.ndarray | None,
    previous_target: np.ndarray | None,
) -> dict[str, object]:
    pred = crop_border(prediction, crop)
    gt = crop_border(target, crop)
    temporal_error = float("nan")
    pred_luma = cv2.cvtColor(pred, cv2.COLOR_RGB2GRAY)
    gt_luma = cv2.cvtColor(gt, cv2.COLOR_RGB2GRAY)
    gradient_squared_error = 0.0
    for dx, dy in ((1, 0), (0, 1)):
        pred_gradient = cv2.Sobel(pred_luma, cv2.CV_32F, dx, dy, ksize=3)
        gt_gradient = cv2.Sobel(gt_luma, cv2.CV_32F, dx, dy, ksize=3)
        gradient_squared_error += float(np.mean((pred_gradient - gt_gradient) ** 2))
    if previous_prediction is not None and previous_target is not None:
        pred_delta = pred - crop_border(previous_prediction, crop)
        gt_delta = gt - crop_border(previous_target, crop)
        temporal_error = float(np.sqrt(np.mean((pred_delta - gt_delta) ** 2)))
    return {
        "sequence": sequence,
        "method": method,
        "frame": frame_index,
        "psnr": psnr(pred, gt),
        "ssim": ssim(pred, gt),
        "gradient_rmse": float(np.sqrt(0.5 * gradient_squared_error)),
        "temporal_rmse": temporal_error,
    }


def aggregate(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    methods = sorted({str(row["method"]) for row in rows})
    result: list[dict[str, object]] = []
    for method in methods:
        selected = [row for row in rows if row["method"] == method]
        temporal = np.array([float(row["temporal_rmse"]) for row in selected])
        result.append(
            {
                "method": method,
                "frames": len(selected),
                "psnr": float(np.mean([float(row["psnr"]) for row in selected])),
                "ssim": float(np.mean([float(row["ssim"]) for row in selected])),
                "gradient_rmse": float(
                    np.mean([float(row["gradient_rmse"]) for row in selected])
                ),
                "temporal_rmse": float(np.nanmean(temporal)),
            }
        )
    return result


def save_metric_figure(
    rows: list[dict[str, object]], path: Path, perceptual_method: str
) -> None:
    methods = [str(row["method"]) for row in rows]
    psnr_values = [float(row["psnr"]) for row in rows]
    temporal = [float(row["temporal_rmse"]) for row in rows]
    colors = [
        "#231F20" if name == "basicvsr" else
        "#E4572E" if name == perceptual_method else
        "#22A699" if name.startswith("freq_") else "#7656A8"
        for name in methods
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    axes[0].barh(methods, psnr_values, color=colors)
    axes[0].axvline(next(v for n, v in zip(methods, psnr_values) if n == "basicvsr"),
                    color="#231F20", linestyle="--", linewidth=1)
    axes[0].set_xlabel("PSNR (dB) — higher is better")
    axes[0].set_xlim(min(psnr_values) - 0.3, max(psnr_values) + 0.3)
    axes[0].set_title("Distortion")
    axes[1].barh(methods, temporal, color=colors)
    axes[1].set_xlabel("Temporal residual RMSE — lower is better")
    axes[1].set_title("Temporal fidelity")
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="x", alpha=0.2)
    fig.suptitle("Frequency-separated fusion and oracle ceiling", fontsize=16, fontweight="bold")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_calibration_figure(
    rows: list[dict[str, object]], path: Path, perceptual_label: str
) -> None:
    centers = [float(row["weight_center"]) for row in rows]
    fractions = [float(row["perceptual_better_fraction"]) for row in rows]
    advantages = [float(row["mean_advantage"]) for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    axes[0].plot(centers, fractions, marker="o", color="#E4572E", linewidth=2)
    axes[0].set(
        xlabel="Gate confidence", ylabel=f"P({perceptual_label} locally better)", ylim=(0, 1)
    )
    axes[1].axhline(0, color="#231F20", linewidth=1)
    axes[1].plot(centers, advantages, marker="o", color="#22A699", linewidth=2)
    axes[1].set(xlabel="Gate confidence", ylabel="Mean local MSE advantage")
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(alpha=0.2)
    fig.suptitle("Does the hand-crafted gate select the right expert?", fontsize=15, fontweight="bold")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    sequences = sorted(path for path in (args.benchmark / "sequences").iterdir() if path.is_dir())
    if not sequences:
        raise ValueError("No benchmark sequences found")
    args.output.mkdir(parents=True, exist_ok=True)
    frame_rows: list[dict[str, object]] = []
    sampled_scores: list[np.ndarray] = []
    sampled_labels: list[np.ndarray] = []
    sampled_advantages: list[np.ndarray] = []
    oracle_stats: list[dict[str, object]] = []

    for sequence in sequences:
        stable_paths = list_frames(sequence / "basicvsr" / "frames")
        perceptual_paths = list_frames(sequence / args.perceptual_method / "frames")
        gt_paths = list_frames(sequence / "gt")
        count = min(len(stable_paths), len(perceptual_paths), len(gt_paths))
        if args.max_frames is not None:
            count = min(count, args.max_frames)
        previous: dict[str, np.ndarray] = {}
        previous_gt: np.ndarray | None = None
        previous_luma: np.ndarray | None = None
        better_pixels = 0
        total_pixels = 0
        print(f"[{sequence.name}] {count} frames", flush=True)
        for index in range(count):
            stable = read_rgb(stable_paths[index])
            perceptual = read_rgb(perceptual_paths[index])
            gt = read_rgb(gt_paths[index])
            gate, previous_luma = confidence_map_frame(
                stable, perceptual, previous_luma=previous_luma
            )
            oracle_rgb, oracle_rgb_mask, _ = local_oracle_fusion_frame(
                stable, perceptual, gt, patch_size=args.patch_size, criterion="rgb"
            )
            oracle_detail, oracle_mask, advantage = local_oracle_fusion_frame(
                stable,
                perceptual,
                gt,
                patch_size=args.patch_size,
                criterion="gradient",
            )
            better_pixels += int(np.sum(oracle_mask))
            total_pixels += int(oracle_mask.size)
            stride = args.sample_stride
            sampled_scores.append(gate[::stride, ::stride].reshape(-1))
            sampled_labels.append(oracle_mask[::stride, ::stride].reshape(-1))
            sampled_advantages.append(advantage[::stride, ::stride].reshape(-1))

            predictions: dict[str, np.ndarray] = {
                "basicvsr": stable,
                args.perceptual_method: perceptual,
                f"oracle_rgb_patch{args.patch_size}": oracle_rgb,
                f"oracle_detail_patch{args.patch_size}": oracle_detail,
            }
            for variant in VARIANTS:
                predictions[variant.name] = frequency_residual_fusion_frame(
                    stable,
                    perceptual,
                    alpha=variant.alpha,
                    weight=gate if variant.gated else None,
                    sigma=args.sigma,
                )
            for method, prediction in predictions.items():
                frame_rows.append(
                    metric_row(
                        sequence.name,
                        method,
                        index,
                        prediction,
                        gt,
                        args.crop_border,
                        previous.get(method),
                        previous_gt,
                    )
                )
                previous[method] = prediction
            previous_gt = gt

            if index == count // 2:
                sample_dir = args.output / "samples" / sequence.name
                write_rgb(sample_dir / "basicvsr.png", stable)
                write_rgb(sample_dir / f"{args.perceptual_method}.png", perceptual)
                write_rgb(sample_dir / "oracle_rgb.png", oracle_rgb)
                write_rgb(sample_dir / "oracle_detail.png", oracle_detail)
                write_rgb(sample_dir / "freq_uniform_a020.png", predictions["freq_uniform_a020"])
                write_rgb(sample_dir / "freq_gated_a020.png", predictions["freq_gated_a020"])
                cv2.imwrite(str(sample_dir / "gate.png"), (np.clip(gate, 0, 1) * 255).astype(np.uint8))
                cv2.imwrite(str(sample_dir / "oracle_rgb_mask.png"), (oracle_rgb_mask.astype(np.uint8) * 255))
                cv2.imwrite(str(sample_dir / "oracle_detail_mask.png"), (oracle_mask.astype(np.uint8) * 255))
            if (index + 1) % 20 == 0:
                print(f"  {index + 1}/{count}", flush=True)
        oracle_stats.append(
            {
                "sequence": sequence.name,
                "perceptual_selected_fraction": better_pixels / total_pixels,
                "pixels": total_pixels,
            }
        )

    aggregate_rows = aggregate(frame_rows)
    scores = np.concatenate(sampled_scores)
    labels = np.concatenate(sampled_labels)
    advantages = np.concatenate(sampled_advantages)
    calibration_rows: list[dict[str, object]] = []
    bins = np.linspace(0.0, 1.0, 11)
    for lower, upper in zip(bins[:-1], bins[1:]):
        selected = (scores >= lower) & (scores < upper if upper < 1.0 else scores <= upper)
        if not np.any(selected):
            continue
        calibration_rows.append(
            {
                "weight_lower": lower,
                "weight_upper": upper,
                "weight_center": 0.5 * (lower + upper),
                "samples": int(np.sum(selected)),
                "perceptual_better_fraction": float(np.mean(labels[selected])),
                "mean_advantage": float(np.mean(advantages[selected])),
            }
        )
    summary_rows = [
        {
            "gate_auc": safe_auc(labels, scores),
            "sampled_pixels": len(scores),
            "perceptual_better_fraction": float(np.mean(labels)),
            "mean_gate_when_perceptual_better": float(np.mean(scores[labels])) if np.any(labels) else float("nan"),
            "mean_gate_when_basicvsr_better": float(np.mean(scores[~labels])) if np.any(~labels) else float("nan"),
        }
    ]
    write_csv(args.output / "advanced_per_frame.csv", frame_rows)
    write_csv(args.output / "advanced_metrics.csv", aggregate_rows)
    write_csv(args.output / "oracle_selection.csv", oracle_stats)
    write_csv(args.output / "gate_calibration.csv", calibration_rows)
    write_csv(args.output / "gate_summary.csv", summary_rows)
    save_metric_figure(
        aggregate_rows, args.output / "advanced_metrics.png", args.perceptual_method
    )
    save_calibration_figure(
        calibration_rows, args.output / "gate_calibration.png", args.perceptual_method
    )
    print("\nAggregate results")
    for row in aggregate_rows:
        print(
            f"{row['method']:24s} PSNR={row['psnr']:.3f} "
            f"SSIM={row['ssim']:.4f} grad={row['gradient_rmse']:.5f} "
            f"tRMSE={row['temporal_rmse']:.5f}"
        )
    print(f"Gate AUC={summary_rows[0]['gate_auc']:.4f}")
    print(f"Saved advanced analysis to {args.output}")


if __name__ == "__main__":
    main()

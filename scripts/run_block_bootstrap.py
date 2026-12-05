from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Paired moving-block bootstrap for advanced fusion effects"
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", default="basicvsr")
    parser.add_argument("--block-size", type=int, default=10)
    parser.add_argument("--resamples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=3201)
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def block_effects(
    rows: list[dict[str, str]],
    baseline: str,
    method: str,
    metric: str,
    block_size: int,
) -> np.ndarray:
    by_sequence: dict[str, dict[str, dict[int, float]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for row in rows:
        value = float(row[metric])
        if np.isfinite(value):
            by_sequence[row["sequence"]][row["method"]][int(row["frame"])] = value

    effects: list[float] = []
    lower_is_better = metric in {"gradient_rmse", "temporal_rmse"}
    for methods in by_sequence.values():
        baseline_values = methods.get(baseline, {})
        method_values = methods.get(method, {})
        shared = sorted(set(baseline_values) & set(method_values))
        for start in range(0, len(shared), block_size):
            frames = shared[start : start + block_size]
            if not frames:
                continue
            raw = np.array(
                [method_values[index] - baseline_values[index] for index in frames],
                dtype=np.float64,
            )
            effects.append(float(np.mean(-raw if lower_is_better else raw)))
    return np.asarray(effects, dtype=np.float64)


def bootstrap_summary(
    effects: np.ndarray, resamples: int, rng: np.random.Generator
) -> tuple[float, float, float, float]:
    if len(effects) < 2:
        raise ValueError("At least two temporal blocks are required")
    samples = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        selected = rng.integers(0, len(effects), size=len(effects))
        samples[index] = float(np.mean(effects[selected]))
    low, high = np.percentile(samples, [2.5, 97.5])
    return (
        float(np.mean(effects)),
        float(low),
        float(high),
        float(np.mean(samples > 0.0)),
    )


def main() -> None:
    args = parse_args()
    if args.block_size < 1:
        raise ValueError("block-size must be positive")
    rows = read_rows(args.input)
    methods = sorted({row["method"] for row in rows} - {args.baseline, "realesrgan"})
    metrics = ["psnr", "ssim", "gradient_rmse", "temporal_rmse"]
    rng = np.random.default_rng(args.seed)
    output_rows: list[dict[str, object]] = []
    for method in methods:
        for metric in metrics:
            effects = block_effects(
                rows, args.baseline, method, metric, args.block_size
            )
            estimate, low, high, probability = bootstrap_summary(
                effects, args.resamples, rng
            )
            output_rows.append(
                {
                    "method": method,
                    "metric": metric,
                    "improvement": estimate,
                    "ci95_low": low,
                    "ci95_high": high,
                    "probability_improvement": probability,
                    "temporal_blocks": len(effects),
                    "block_size": args.block_size,
                    "resamples": args.resamples,
                    "seed": args.seed,
                }
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"Saved {len(output_rows)} paired bootstrap estimates to {args.output}")


if __name__ == "__main__":
    main()

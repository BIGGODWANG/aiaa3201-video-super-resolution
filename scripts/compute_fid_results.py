from __future__ import annotations

import argparse
import csv
from pathlib import Path

from vsr_project.io import load_sequence
from vsr_project.metrics import crop_border
from vsr_project.perceptual_metrics import FIDEvaluator
from vsr_project.pipeline import select_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute dataset-level FID from an existing benchmark directory"
    )
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--crop-border", type=int, default=4)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    args = parse_args()
    metrics_path = args.benchmark / "metrics_aggregate.csv"
    rows = read_csv(metrics_path)
    sequence_root = args.benchmark / "sequences"
    sequences = sorted(path for path in sequence_root.iterdir() if path.is_dir())
    if not sequences:
        raise ValueError(f"No sequences found under {sequence_root}")
    device = select_device(args.device)

    for row in rows:
        method = row["method"]
        evaluator = FIDEvaluator(device)
        for sequence in sequences:
            prediction = crop_border(
                load_sequence(sequence / method / "frames"), args.crop_border
            )
            target = crop_border(load_sequence(sequence / "gt"), args.crop_border)
            evaluator.update(prediction, target, batch_size=args.batch_size)
            del prediction, target
        row["fid"] = f"{evaluator.compute():.9f}"
        print(f"{method:18s} FID={float(row['fid']):.4f}")

    fieldnames = list(rows[0].keys())
    if "fid" not in fieldnames:
        fieldnames.append("fid")
    with metrics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Updated {metrics_path}")


if __name__ == "__main__":
    main()

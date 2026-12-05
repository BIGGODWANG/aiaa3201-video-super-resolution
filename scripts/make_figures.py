from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "tmp" / "matplotlib"))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from vsr_project.io import read_rgb


LABELS = {
    "bicubic": "Bicubic",
    "lanczos": "Lanczos",
    "temporal_aligned": "Aligned average",
    "compact_edsr": "Compact EDSR",
    "basicvsr": "BasicVSR",
    "realesrgan": "Real-ESRGAN",
    "tecogan": "TecoGAN",
    "adaptive_hybrid": "Ours: adaptive",
}
REPORT_METHODS = (
    "bicubic", "basicvsr", "realesrgan", "tecogan", "adaptive_hybrid"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create report-ready benchmark figures")
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--frame", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--crop",
        type=int,
        nargs=4,
        metavar=("X", "Y", "WIDTH", "HEIGHT"),
        help="Detail crop in HR pixels; defaults to a centered quarter-frame crop.",
    )
    parser.add_argument("--ablation", type=Path)
    parser.add_argument("--wild", type=Path, help="Optional run_wild.py output root")
    parser.add_argument("--wild-frame", type=int, default=24)
    parser.add_argument(
        "--wild-crop",
        type=int,
        nargs=4,
        metavar=("X", "Y", "WIDTH", "HEIGHT"),
    )
    return parser.parse_args()


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def save_both(figure: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(stem.with_suffix(".png"), dpi=240, bbox_inches="tight")
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def metric_bars(rows: list[dict[str, str]], output: Path) -> None:
    rows = [row for row in rows if row.get("sequence") == "ALL"]
    methods = [row["method"] for row in rows]
    labels = [LABELS.get(method, method) for method in methods]
    has_lpips = all(row.get("lpips") not in (None, "") for row in rows)
    metrics = [("psnr", "PSNR (dB)", True), ("ssim", "SSIM", True)]
    if has_lpips:
        metrics.extend([("lpips", "LPIPS ↓", False), ("tlpips_error", "tLPIPS error ↓", False)])
    figure, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.7))
    axes = np.atleast_1d(axes)
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(rows)))
    for axis, (key, title, _) in zip(axes, metrics, strict=True):
        values = [float(row[key]) for row in rows]
        bars = axis.bar(range(len(values)), values, color=colors)
        axis.set_title(title, fontsize=11, weight="bold")
        axis.set_xticks(range(len(labels)), labels, rotation=35, ha="right", fontsize=8)
        axis.grid(axis="y", alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
        for bar, value in zip(bars, values, strict=True):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    figure.suptitle("REDS4 x4 video super-resolution benchmark", fontsize=13, weight="bold")
    figure.tight_layout()
    save_both(figure, output / "benchmark_metrics")


def comparison_grid(
    benchmark: Path,
    sequence: str,
    frame: int,
    crop: tuple[int, int, int, int] | None,
    output: Path,
) -> None:
    sequence_root = benchmark / "sequences" / sequence
    frame_name = f"{frame:08d}.png"
    items = [("Ground truth", sequence_root / "gt" / frame_name)] + [
        (LABELS[method], sequence_root / method / "frames" / frame_name)
        for method in REPORT_METHODS
        if (sequence_root / method / "frames" / frame_name).exists()
    ]
    images = [(label, read_rgb(path)) for label, path in items]
    height, width = images[0][1].shape[:2]
    if crop is None:
        crop_width, crop_height = max(96, width // 4), max(72, height // 4)
        x = (width - crop_width) // 2
        y = (height - crop_height) // 2
    else:
        x, y, crop_width, crop_height = crop
    if x < 0 or y < 0 or x + crop_width > width or y + crop_height > height:
        raise ValueError(f"Crop {(x, y, crop_width, crop_height)} exceeds {width}x{height}")

    columns = len(images)
    figure, axes = plt.subplots(2, columns, figsize=(3.1 * columns, 6.2))
    for column, (label, image) in enumerate(images):
        axes[0, column].imshow(image)
        axes[0, column].add_patch(
            Rectangle((x, y), crop_width, crop_height, fill=False, edgecolor="#ffcc33", linewidth=2)
        )
        axes[0, column].set_title(label, fontsize=10, weight="bold")
        axes[0, column].axis("off")
        axes[1, column].imshow(image[y : y + crop_height, x : x + crop_width])
        axes[1, column].axis("off")
    axes[0, 0].set_ylabel("Full frame", fontsize=10)
    axes[1, 0].set_ylabel("Detail crop", fontsize=10)
    figure.suptitle(f"Qualitative comparison — {sequence}, frame {frame}", fontsize=14, weight="bold")
    figure.tight_layout()
    save_both(figure, output / f"comparison_{sequence}_{frame:03d}")


def ablation_plot(path: Path, output: Path) -> None:
    rows = load_csv(path)
    labels = [row["configuration"].replace("_", "\n") for row in rows]
    psnr = [float(row["psnr"]) for row in rows]
    lpips = [float(row["lpips"]) for row in rows] if rows[0].get("lpips") else None
    figure, axes = plt.subplots(1, 2 if lpips else 1, figsize=(12 if lpips else 7, 4))
    axes = np.atleast_1d(axes)
    axes[0].bar(range(len(rows)), psnr, color="#326fa8")
    axes[0].set_title("Fusion ablation: PSNR", weight="bold")
    axes[0].set_ylabel("dB")
    axes[0].set_xticks(range(len(rows)), labels, rotation=30, ha="right", fontsize=7)
    axes[0].grid(axis="y", alpha=0.25)
    if lpips is not None:
        axes[1].bar(range(len(rows)), lpips, color="#d07843")
        axes[1].set_title("Fusion ablation: LPIPS ↓", weight="bold")
        axes[1].set_xticks(range(len(rows)), labels, rotation=30, ha="right", fontsize=7)
        axes[1].grid(axis="y", alpha=0.25)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    save_both(figure, output / "fusion_ablation")


def wild_grid(
    root: Path,
    frame: int,
    crop: tuple[int, int, int, int] | None,
    output: Path,
) -> None:
    frame_name = f"{frame:08d}.png"
    entries = [
        ("Bicubic", root / "bicubic" / "frames" / frame_name),
        ("BasicVSR", root / "basicvsr" / "frames" / frame_name),
        ("Real-ESRGAN", root / "realesrgan" / "frames" / frame_name),
        ("Adaptive hybrid", root / "adaptive_hybrid" / "frames" / frame_name),
        ("Perceptual weight", root / "adaptive_hybrid" / "masks" / frame_name),
    ]
    missing = [str(path) for _, path in entries if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing wild-video figure inputs: {missing}")
    images = [(label, read_rgb(path)) for label, path in entries]
    height, width = images[0][1].shape[:2]
    if crop is None:
        crop_width, crop_height = width // 3, height // 3
        x, y = (width - crop_width) // 2, (height - crop_height) // 2
    else:
        x, y, crop_width, crop_height = crop
    if x < 0 or y < 0 or x + crop_width > width or y + crop_height > height:
        raise ValueError(f"Wild crop {(x, y, crop_width, crop_height)} exceeds {width}x{height}")

    figure, axes = plt.subplots(2, len(images), figsize=(15.5, 6.2))
    for column, (label, image) in enumerate(images):
        axes[0, column].imshow(image)
        axes[0, column].add_patch(
            Rectangle((x, y), crop_width, crop_height, fill=False, edgecolor="#ffcc33", linewidth=2)
        )
        axes[0, column].set_title(label, fontsize=10, weight="bold")
        axes[0, column].axis("off")
        axes[1, column].imshow(image[y : y + crop_height, x : x + crop_width])
        axes[1, column].axis("off")
    figure.suptitle(f"Unpaired Bus proxy — frame {frame}", fontsize=14, weight="bold")
    figure.tight_layout()
    save_both(figure, output / f"wild_bus_{frame:03d}")


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    metric_bars(load_csv(args.benchmark / "metrics_aggregate.csv"), args.output)
    comparison_grid(
        args.benchmark,
        args.sequence,
        args.frame,
        tuple(args.crop) if args.crop else None,
        args.output,
    )
    if args.ablation:
        ablation_plot(args.ablation, args.output)
    if args.wild:
        wild_grid(
            args.wild,
            args.wild_frame,
            tuple(args.wild_crop) if args.wild_crop else None,
            args.output,
        )
    print(f"Saved PNG and vector PDF figures to {args.output}")


if __name__ == "__main__":
    main()

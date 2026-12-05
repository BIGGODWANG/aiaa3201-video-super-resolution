from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vsr_project.fusion import adaptive_fusion
from vsr_project.io import load_sequence, write_sequence
from vsr_project.metrics import crop_border, evaluate_sequence
from vsr_project.perceptual_metrics import LPIPSEvaluator, compute_lpips_metrics
from vsr_project.pipeline import select_device


@dataclass(frozen=True)
class Configuration:
    name: str
    max_weight: float
    use_texture: bool = True
    use_disagreement: bool = True
    use_temporal: bool = True


CONFIGURATIONS = (
    Configuration("stable_only", 0.0),
    Configuration("full_w015", 0.15),
    Configuration("full_w025", 0.25),
    Configuration("full_w035", 0.35),
    Configuration("full_w050", 0.50),
    Configuration("uniform_w035", 0.35, False, False, False),
    Configuration("no_texture_w035", 0.35, False, True, True),
    Configuration("no_disagreement_w035", 0.35, True, False, True),
    Configuration("no_temporal_w035", 0.35, True, True, False),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ablate adaptive Part 3 fusion terms")
    parser.add_argument("--stable", type=Path, required=True)
    parser.add_argument("--perceptual", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--crop-border", type=int, default=4)
    parser.add_argument("--color-space", choices=["rgb", "y"], default="rgb")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--skip-lpips", action="store_true")
    parser.add_argument(
        "--save-frames",
        action="store_true",
        help="Save every ablation output and normalized mask in addition to the table.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stable = load_sequence(args.stable)
    perceptual = load_sequence(args.perceptual)
    gt = load_sequence(args.gt)
    if stable.shape != perceptual.shape or stable.shape != gt.shape:
        raise ValueError(
            f"Expected matching stable/perceptual/GT shapes, got "
            f"{stable.shape}, {perceptual.shape}, and {gt.shape}"
        )

    device = select_device(args.device)
    lpips_evaluator = None if args.skip_lpips else LPIPSEvaluator(device)
    cropped_gt = crop_border(gt, args.crop_border)
    rows: list[dict[str, object]] = []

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
            values.update(
                compute_lpips_metrics(
                    crop_border(fused, args.crop_border),
                    cropped_gt,
                    device=device,
                    batch_size=args.batch_size,
                    evaluator=lpips_evaluator,
                )
            )
        row = {
            "configuration": config.name,
            "max_weight": config.max_weight,
            "texture": config.use_texture,
            "disagreement": config.use_disagreement,
            "temporal": config.use_temporal,
            "mean_perceptual_weight": float(np.mean(masks)),
            **values,
        }
        rows.append(row)
        if args.save_frames:
            write_sequence(args.output / config.name / "frames", fused)
            normalized = masks / max(config.max_weight, 1e-8)
            mask_rgb = np.repeat(normalized[..., None], 3, axis=3)
            write_sequence(args.output / config.name / "masks", mask_rgb)
        print(
            f"{config.name:24s} PSNR={values['psnr']:.3f} "
            f"SSIM={values['ssim']:.5f} mean_weight={np.mean(masks):.4f}"
        )

    args.output.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "configuration",
        "max_weight",
        "texture",
        "disagreement",
        "temporal",
        "mean_perceptual_weight",
        "frames",
        "psnr",
        "ssim",
    ]
    if not args.skip_lpips:
        fieldnames.extend(["lpips", "tlpips_pred", "tlpips_gt", "tlpips_error"])
    with (args.output / "ablation.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

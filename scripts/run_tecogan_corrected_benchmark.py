from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from vsr_project.io import load_sequence, write_sequence, write_video
from vsr_project.metrics import crop_border, evaluate_sequence
from vsr_project.perceptual_metrics import FIDEvaluator, LPIPSEvaluator, compute_lpips_metrics
from vsr_project.pipeline import select_device
from vsr_project.tecogan import infer_tecogan, load_tecogan


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run TecoGAN on the saved LR/GT sequences of an existing benchmark"
    )
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--crop-border", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--warmup-frames", type=int, default=5)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--compute-fid", action="store_true")
    parser.add_argument("--no-videos", action="store_true")
    parser.add_argument(
        "--reuse-existing", action="store_true",
        help="Evaluate existing TecoGAN frames instead of rerunning inference",
    )
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.reuse_existing and (args.output / "protocol.json").exists():
        raise FileExistsError("Use a fresh output directory to preserve versioned results")
    with args.checkpoint.open("rb") as handle:
        weight_sha = hashlib.file_digest(handle,"sha256").hexdigest()
    (args.output / "protocol.json").write_text(json.dumps({"feedback":"raw, output clipped","checkpoint_sha256":weight_sha,"benchmark":str(args.benchmark),"amp":not args.fp32,"crop_border":args.crop_border,"warmup":args.warmup_frames,"max_frames":args.max_frames,"compute_fid":args.compute_fid,"fps":args.fps,"fps_note":"assumed for review; does not affect paired metrics","standard_input_only":True,"training":False},indent=2),encoding="utf-8")
    sequence_root = args.benchmark / "sequences"
    sequences = sorted(path for path in sequence_root.iterdir() if path.is_dir())
    if not sequences:
        raise ValueError(f"No benchmark sequences found under {sequence_root}")
    torch.set_num_threads(4)
    device = select_device(args.device)
    model = None if args.reuse_existing else load_tecogan(args.checkpoint, device)
    lpips_evaluator = LPIPSEvaluator(device)
    rows: list[dict[str, object]] = []

    for sequence in sequences:
        lr = load_sequence(sequence / "input_lr")
        gt = load_sequence(sequence / "gt")
        if args.max_frames is not None:
            lr, gt = lr[:args.max_frames], gt[:args.max_frames]
        frame_dir = args.output / "sequences" / sequence.name / "tecogan" / "frames"
        if args.reuse_existing:
            prediction = load_sequence(frame_dir)[:len(gt)]
            runtime = float("nan")
            peak_mb = float("nan")
        else:
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            prediction = infer_tecogan(
                model,
                lr,
                device,
                warmup_frames=args.warmup_frames,
                use_amp=not args.fp32,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
            else:
                peak_mb = 0.0
            runtime = time.perf_counter() - start
            write_sequence(frame_dir, prediction)
            if not args.no_videos:
                write_video(frame_dir.parent / "tecogan.mp4", prediction, fps=args.fps)

        values = evaluate_sequence(prediction, gt, crop=args.crop_border)
        values.update(
            compute_lpips_metrics(
                crop_border(prediction, args.crop_border),
                crop_border(gt, args.crop_border),
                device=device,
                batch_size=args.batch_size,
                evaluator=lpips_evaluator,
            )
        )
        rows.append(
            {
                "sequence": sequence.name,
                "method": "tecogan",
                **values,
                "runtime_seconds": runtime,
                "seconds_per_frame": runtime / len(gt),
                "peak_vram_mb": peak_mb,
            }
        )
        write_csv(args.output / "metrics_per_sequence.csv", rows)
        print(
            f"[{sequence.name}] PSNR={values['psnr']:.3f} SSIM={values['ssim']:.4f} "
            f"LPIPS={values['lpips']:.4f} tLPIPS-error={values['tlpips_error']:.4f} "
            f"time={runtime:.1f}s",
            flush=True,
        )

    weights = np.array([float(row["frames"]) for row in rows])
    aggregate: dict[str, object] = {
        "sequence": "ALL", "method": "tecogan", "frames": int(weights.sum())
    }
    for key in (
        "psnr", "ssim", "lpips", "tlpips_pred", "tlpips_gt", "tlpips_error",
        "seconds_per_frame",
    ):
        aggregate[key] = float(np.average([float(row[key]) for row in rows], weights=weights))
    aggregate["runtime_seconds"] = float(np.nansum([float(row["runtime_seconds"]) for row in rows]))
    aggregate["peak_vram_mb"] = float(np.nanmax([float(row["peak_vram_mb"]) for row in rows]))

    if args.compute_fid:
        evaluator = FIDEvaluator(device)
        for sequence in sequences:
            prediction = crop_border(load_sequence(args.output / "sequences" / sequence.name / "tecogan" / "frames"), args.crop_border)
            target = crop_border(load_sequence(sequence / "gt")[:len(prediction)], args.crop_border)
            evaluator.update(prediction, target, batch_size=args.batch_size)
        aggregate["fid"] = evaluator.compute()
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "metrics_per_sequence.csv", rows)
    write_csv(args.output / "metrics_aggregate.csv", [aggregate])
    print("Aggregate:", aggregate)


if __name__ == "__main__":
    main()

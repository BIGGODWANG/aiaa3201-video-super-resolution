"""Evaluate the supplied Vimeo ZIP without extracting it or inventing GT frames."""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("MPLCONFIGDIR", "tmp/matplotlib_vimeo_raw_v2")
import json
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch

from vsr_project.baselines import bicubic, lanczos, temporal_average
from vsr_project.basicvsr import infer_basicvsr, load_basicvsr
from vsr_project.edvr import infer_edvr, load_edvr
from vsr_project.fusion import adaptive_fusion
from vsr_project.io import write_rgb, write_video
from vsr_project.metrics import crop_border, evaluate_sequence
from vsr_project.models import infer_sequence, load_compact_edsr
from vsr_project.perceptual_metrics import FIDEvaluator, LPIPSEvaluator
from vsr_project.pipeline import select_device
from vsr_project.realesrgan import infer_realesrgan, load_realesrgan
from vsr_project.tecogan import infer_tecogan, load_tecogan

ROOT = "vimeo_super_resolution_test/"
METHODS = ["tecogan"]
FID_STATES = [f"{kind}_features_{stat}" for kind in ("real", "fake")
              for stat in ("sum", "cov_sum", "num_samples")]


def save_checkpoint(path, rows, fids, signature):
    states = {name: {key: getattr(evaluator.metric, key).cpu() for key in FID_STATES}
              for name, evaluator in fids.items()}
    temporary = path.with_suffix(".tmp")
    torch.save({"rows": rows, "fids": states, "signature": signature}, temporary)
    temporary.replace(path)


def read_frame(archive: zipfile.ZipFile, name: str) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(archive.read(ROOT + name), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Invalid image: {name}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def select_sequences(sequences: list[str], limit: int | None) -> list[str]:
    if limit is None:
        return sequences
    if limit < 1 or limit > len(sequences):
        raise ValueError("Sequence limit must be between 1 and the test set size")
    # Spread a subset across the supplied list; do not select based on results.
    return [sequences[i] for i in np.linspace(0, len(sequences) - 1, limit, dtype=int)]


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/vimeo_super_resolution_test.zip"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="Deterministic subset; omit for all 7824 clips")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--demo-count", type=int, default=8)
    parser.add_argument("--compute-fid", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume the last 100-clip checkpoint")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "metrics_per_sequence.csv").exists() and not args.resume:
        raise FileExistsError("Use a new output directory to preserve earlier results")
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    device = select_device(args.device)
    checkpoints = Path("checkpoints")
    assert device.type == "cuda", "Full re-evaluation expects CUDA"
    print(f"Loading corrected TecoGAN on {device}", flush=True)
    models = {"tecogan": load_tecogan(checkpoints / "TecoGAN_official_x4.pth", device)}
    lpips = LPIPSEvaluator(device)
    fids = {name: FIDEvaluator(device) for name in METHODS} if args.compute_fid else {}
    rows = []
    started = time.perf_counter()
    with zipfile.ZipFile(args.archive) as archive:
        all_sequences = archive.read(ROOT + "sep_testlist.txt").decode().splitlines()
        sequences = select_sequences(all_sequences, args.limit)
        if args.limit is None:
            assert len(sequences) == len(set(sequences)) == 7824
        demo_sequences = set(select_sequences(sequences, min(args.demo_count, len(sequences)))) if args.demo_count > 0 else set()
        manifest = {
            "archive": str(args.archive), "archive_bytes": args.archive.stat().st_size,
            "sequences": sequences, "total_available": len(all_sequences),
            "subset": len(sequences) != len(all_sequences), "methods": METHODS,
            "protocol": {"scale": 4, "crop_border": 4, "color_space": "rgb",
                         "input": "low_resolution/im1..im7.png", "target": "target/im4.png",
                         "scored_frame": 4, "lpips_network": "alex",
                         "temporal": "prediction-only LPIPS within each seven-frame clip; no GT temporal error",
                         "fid": "center frames only" if args.compute_fid else "not computed",
                         "demo_fps": 24, "demo_fps_note": "playback assumption, not source metadata",
                         "amp": True, "feedback": "raw state, exported output clipped",
                         "warmup_frames": 5, "checkpoint_sha256": hashlib.sha256((checkpoints / "TecoGAN_official_x4.pth").read_bytes()).hexdigest(),
                         "inference_code_sha256": hashlib.sha256(Path("src/vsr_project/tecogan.py").read_bytes()).hexdigest(),
                         "training": False},
            "torch": torch.__version__, "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "complete": False,
        }
        manifest_path = args.output / "environment.json"
        signature = {"sequences": sequences, "archive_bytes": args.archive.stat().st_size,
                     "archive_mtime_ns": args.archive.stat().st_mtime_ns,
                     "protocol": manifest["protocol"], "methods": METHODS}
        checkpoint = args.output / "resume.pt"
        completed = 0
        if args.resume:
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if saved["signature"] != signature:
                raise ValueError("Resume configuration or input archive differs")
            rows = saved["rows"]
            completed = len(rows) // len(METHODS)
            for name, states in saved["fids"].items():
                for key, value in states.items():
                    setattr(fids[name].metric, key, value.to(device))
                # FID sets these non-tensor attributes during its first update.
                # Feature extraction here runs in float32 outside autocast.
                fids[name].metric.orig_dtype = torch.float32
                fids[name].metric._update_count = completed * 2
            # Discard CSV rows after the last synchronized FID checkpoint.
            write_csv(args.output / "metrics_per_sequence.csv", rows)
            print(f"Resuming after {completed} clips", flush=True)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        for index, sequence in enumerate(sequences):
            if index < completed:
                continue
            lr = np.stack([read_frame(archive, f"low_resolution/{sequence}/im{i}.png") for i in range(1, 8)])
            gt = read_frame(archive, f"target/{sequence}/im4.png")[None]
            if gt.shape[1:3] != (lr.shape[1] * 4, lr.shape[2] * 4):
                raise ValueError(f"Unexpected x4 pair shape: {sequence}")
            target = crop_border(gt, 4)
            predictions = {}
            runtimes = {}
            for method in METHODS:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                tick = time.perf_counter()
                if method == "bicubic":
                    prediction = bicubic(lr, 4)
                elif method == "lanczos":
                    prediction = lanczos(lr, 4)
                elif method == "temporal_aligned":
                    prediction = temporal_average(lr, 4, align=True)
                elif method == "compact_edsr":
                    prediction = infer_sequence(models[method], lr, device)
                elif method == "edvr":
                    prediction = infer_edvr(models[method], lr, device, batch_size=2)
                elif method == "basicvsr":
                    prediction = infer_basicvsr(models[method], lr, device)
                elif method == "realesrgan":
                    prediction = infer_realesrgan(models[method], lr, device)
                elif method == "tecogan":
                    prediction = infer_tecogan(models[method], lr, device)
                else:
                    prediction = adaptive_fusion(predictions["basicvsr"], predictions["realesrgan"])[0]
                if device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - tick
                if method == "adaptive_hybrid":
                    elapsed += runtimes["basicvsr"] + runtimes["realesrgan"]
                runtimes[method] = elapsed
                peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0
                if method in {"basicvsr", "realesrgan"}:
                    predictions[method] = prediction
                if not np.isfinite(prediction).all():
                    raise ValueError(f"Nonfinite predictions: {sequence}/{method}")
                center = crop_border(prediction[3:4], 4)
                values = evaluate_sequence(prediction[3:4], gt, crop=4)
                values["lpips"] = float(lpips.pairwise(center, target).mean())
                cropped = crop_border(prediction, 4)
                values["tlpips_pred"] = float(lpips.pairwise(cropped[1:], cropped[:-1], batch_size=2).mean())
                if fids:
                    fids[method].update(center, target)
                rows.append({"sequence": sequence, "method": method, **values,
                             "inferred_frames": 7, "runtime_seconds": elapsed,
                             "seconds_per_frame": elapsed / 7, "peak_vram_mb": peak})
                if sequence in demo_sequences:
                    folder = args.output / "demos" / sequence.replace("/", "_")
                    write_video(folder / f"{method}.mp4", prediction, fps=24)
                    write_rgb(folder / f"{method}_im4.png", prediction[3])
                    if method == "bicubic":
                        write_rgb(folder / "gt_im4.png", gt[0])
            # Persist after every clip; a crash still leaves all completed rows.
            with (args.output / "metrics_per_sequence.csv").open("a", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                if index == 0:
                    writer.writeheader()
                writer.writerows(rows[-len(METHODS):])
            if index == 0 or (index + 1) % 10 == 0 or index + 1 == len(sequences):
                print(f"[{index+1}/{len(sequences)}] {sequence}; {time.perf_counter()-started:.1f}s", flush=True)
            if (index + 1) % 100 == 0 or index + 1 == len(sequences):
                save_checkpoint(checkpoint, rows, fids, signature)
                manifest.update(completed_sequences=index+1)
                manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        aggregates = []
        for method in METHODS:
            selected = [r for r in rows if r["method"] == method]
            row = {"sequence": "ALL", "method": method, "frames": len(selected), "inferred_frames": len(selected)*7}
            for key in ["psnr", "ssim", "lpips", "tlpips_pred", "seconds_per_frame"]:
                row[key] = float(np.mean([r[key] for r in selected]))
            row["peak_vram_mb"] = max(r["peak_vram_mb"] for r in selected)
            row["fid"] = fids[method].compute() if fids else ""
            aggregates.append(row)
        write_csv(args.output / "metrics_aggregate.csv", aggregates)
        manifest.update(complete=True, elapsed_seconds=time.perf_counter()-started)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from vsr_project.baselines import bicubic
from vsr_project.basicvsr import infer_basicvsr, load_basicvsr
from vsr_project.fusion import adaptive_fusion
from vsr_project.io import load_sequence, write_sequence, write_video
from vsr_project.pipeline import select_device
from vsr_project.realesrgan import infer_realesrgan, load_realesrgan


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run all report methods on an unpaired video")
    parser.add_argument("--input", type=Path, required=True)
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
    parser.add_argument("--chunk-frames", type=int, default=20)
    parser.add_argument("--overlap", type=int, default=2)
    parser.add_argument("--tile-size", type=int, default=192)
    parser.add_argument("--tile-overlap", type=int, default=16)
    parser.add_argument("--max-weight", type=float, default=0.35)
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--fp32", action="store_true")
    return parser.parse_args()


def save(root: Path, name: str, frames, fps: float) -> None:
    write_sequence(root / name / "frames", frames)
    write_video(root / name / f"{name}.mp4", frames, fps=fps)


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    lr = load_sequence(args.input)
    args.output.mkdir(parents=True, exist_ok=True)
    write_sequence(args.output / "input_lr", lr)

    start = time.perf_counter()
    baseline = bicubic(lr, 4)
    save(args.output, "bicubic", baseline, args.fps)
    print(f"bicubic: {time.perf_counter() - start:.2f}s")
    del baseline

    basicvsr = load_basicvsr(args.basicvsr_checkpoint, device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    stable = infer_basicvsr(
        basicvsr,
        lr,
        device,
        chunk_frames=args.chunk_frames,
        overlap=args.overlap,
        use_amp=not args.fp32,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    save(args.output, "basicvsr", stable, args.fps)
    print(f"basicvsr: {time.perf_counter() - start:.2f}s")
    del basicvsr
    if device.type == "cuda":
        torch.cuda.empty_cache()

    realesrgan = load_realesrgan(args.realesrgan_checkpoint, device)
    start = time.perf_counter()
    perceptual = infer_realesrgan(
        realesrgan,
        lr,
        device,
        scale=4,
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap,
        use_amp=not args.fp32,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    save(args.output, "realesrgan", perceptual, args.fps)
    print(f"realesrgan: {time.perf_counter() - start:.2f}s")
    del realesrgan
    if device.type == "cuda":
        torch.cuda.empty_cache()

    start = time.perf_counter()
    fused, masks = adaptive_fusion(stable, perceptual, max_weight=args.max_weight)
    save(args.output, "adaptive_hybrid", fused, args.fps)
    mask_rgb = masks[..., None].repeat(3, axis=3) / max(args.max_weight, 1e-8)
    write_sequence(args.output / "adaptive_hybrid" / "masks", mask_rgb)
    print(f"adaptive_hybrid: {time.perf_counter() - start:.2f}s")


if __name__ == "__main__":
    main()

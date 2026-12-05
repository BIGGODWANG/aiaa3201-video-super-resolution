from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from vsr_project.io import load_sequence
from vsr_project.models import CompactEDSR
from vsr_project.pipeline import select_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train compact EDSR on an HR frame directory")
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scale", type=int, default=4, choices=[2, 4])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--steps-per-epoch", type=int, default=100)
    parser.add_argument("--patch-size", type=int, default=96)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=3201)
    return parser.parse_args()


def sample_batch(
    frames: np.ndarray, patch_size: int, scale: int, batch_size: int = 4
) -> tuple[torch.Tensor, torch.Tensor]:
    patches: list[np.ndarray] = []
    for _ in range(batch_size):
        frame = frames[random.randrange(len(frames))]
        height, width = frame.shape[:2]
        if height < patch_size or width < patch_size:
            raise ValueError(f"Training frames must be at least {patch_size}x{patch_size}")
        top = random.randrange(0, height - patch_size + 1)
        left = random.randrange(0, width - patch_size + 1)
        patch = frame[top : top + patch_size, left : left + patch_size]
        if random.random() < 0.5:
            patch = np.flip(patch, axis=1)
        patches.append(np.ascontiguousarray(patch))
    hr = np.stack(patches).astype(np.float32)
    lr = np.stack(
        [
            cv2.resize(
                patch,
                (patch_size // scale, patch_size // scale),
                interpolation=cv2.INTER_AREA,
            )
            for patch in hr
        ]
    ).astype(np.float32)
    hr_tensor = torch.from_numpy(hr.transpose(0, 3, 1, 2))
    lr_tensor = torch.from_numpy(lr.transpose(0, 3, 1, 2))
    return lr_tensor, hr_tensor


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.patch_size % args.scale:
        raise ValueError("patch-size must be divisible by scale")
    frames = load_sequence(args.train_dir)
    device = select_device(args.device)
    model = CompactEDSR(scale=args.scale).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.L1Loss()
    model.train()
    for epoch in range(1, args.epochs + 1):
        losses: list[float] = []
        for _ in range(args.steps_per_epoch):
            lr_batch, hr_batch = sample_batch(frames, args.patch_size, args.scale)
            lr_batch = lr_batch.to(device)
            hr_batch = hr_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(lr_batch), hr_batch)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        print(f"epoch={epoch:03d} l1={np.mean(losses):.6f}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "scale": args.scale,
            "seed": args.seed,
            "epochs": args.epochs,
        },
        args.output,
    )
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()


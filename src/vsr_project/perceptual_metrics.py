from __future__ import annotations

import numpy as np
import torch


def _to_tensor(frames: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(frames.transpose(0, 3, 1, 2)).float().to(device)


class LPIPSEvaluator:
    def __init__(self, device: torch.device, network: str = "alex") -> None:
        try:
            import lpips
        except ImportError as error:
            raise RuntimeError("Install the optional 'lpips' package") from error
        self.device = device
        self.model = lpips.LPIPS(net=network, verbose=False).to(device).eval()

    @torch.inference_mode()
    def pairwise(
        self, first: np.ndarray, second: np.ndarray, batch_size: int = 8
    ) -> np.ndarray:
        if first.shape != second.shape:
            raise ValueError(f"LPIPS shape mismatch: {first.shape} != {second.shape}")
        values: list[np.ndarray] = []
        for start in range(0, len(first), batch_size):
            stop = min(len(first), start + batch_size)
            a = _to_tensor(first[start:stop], self.device) * 2.0 - 1.0
            b = _to_tensor(second[start:stop], self.device) * 2.0 - 1.0
            distance = self.model(a, b, normalize=False)
            values.append(distance.reshape(-1).float().cpu().numpy())
        return np.concatenate(values).astype(np.float64)


def compute_lpips_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    device: torch.device,
    batch_size: int = 8,
    evaluator: LPIPSEvaluator | None = None,
) -> dict[str, float]:
    evaluator = evaluator or LPIPSEvaluator(device)
    spatial = evaluator.pairwise(prediction, target, batch_size=batch_size)
    result = {"lpips": float(np.mean(spatial))}
    if len(prediction) > 1:
        pred_temporal = evaluator.pairwise(
            prediction[1:], prediction[:-1], batch_size=batch_size
        )
        gt_temporal = evaluator.pairwise(target[1:], target[:-1], batch_size=batch_size)
        result.update(
            {
                "tlpips_pred": float(np.mean(pred_temporal)),
                "tlpips_gt": float(np.mean(gt_temporal)),
                "tlpips_error": float(np.mean(np.abs(pred_temporal - gt_temporal))),
            }
        )
    else:
        result.update({"tlpips_pred": float("nan"), "tlpips_gt": float("nan"), "tlpips_error": float("nan")})
    return result


class FIDEvaluator:
    def __init__(self, device: torch.device, feature: int = 2048) -> None:
        try:
            from torchmetrics.image.fid import FrechetInceptionDistance
        except ImportError as error:
            raise RuntimeError(
                "FID requires torchmetrics[image] and torch-fidelity"
            ) from error
        self.device = device
        self.metric = FrechetInceptionDistance(feature=feature, normalize=True).to(device)

    @torch.inference_mode()
    def update(
        self, prediction: np.ndarray, target: np.ndarray, batch_size: int = 8
    ) -> None:
        if prediction.shape != target.shape:
            raise ValueError(f"FID shape mismatch: {prediction.shape} != {target.shape}")
        for start in range(0, len(prediction), batch_size):
            stop = min(len(prediction), start + batch_size)
            self.metric.update(_to_tensor(target[start:stop], self.device), real=True)
            self.metric.update(_to_tensor(prediction[start:stop], self.device), real=False)

    def compute(self) -> float:
        return float(self.metric.compute().float().cpu())


def compute_fid(
    prediction: np.ndarray,
    target: np.ndarray,
    device: torch.device,
    batch_size: int = 8,
    feature: int = 2048,
) -> float:
    evaluator = FIDEvaluator(device, feature=feature)
    evaluator.update(prediction, target, batch_size=batch_size)
    return evaluator.compute()


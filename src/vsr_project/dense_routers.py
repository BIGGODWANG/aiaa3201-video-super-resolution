"""Independent dense metric-risk predictors; no GT enters deployed prediction."""
import numpy as np
import torch
from torch import nn

WEIGHTS = np.linspace(0, 1, 11, dtype=np.float32)


class DenseMetricRouter(nn.Module):
    def __init__(self):
        super().__init__()
        layers = [nn.Conv2d(18, 24, 3, 2, 1), nn.SiLU(),
                  nn.Conv2d(24, 32, 3, 2, 1), nn.SiLU()]
        for dilation in (1, 2, 4, 8):
            layers += [nn.Conv2d(32, 32, 3, padding=dilation, dilation=dilation), nn.SiLU()]
        layers += [nn.Conv2d(32, 11 * 16, 1), nn.PixelShuffle(4)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        if x.shape[-1] % 4 or x.shape[-2] % 4:
            raise ValueError('HR dimensions must be divisible by four')
        scores = self.net(x)
        # Candidate zero is the known zero relative gain, not a learned threshold.
        return torch.cat([torch.zeros_like(scores[:, :1]), scores[:, 1:]], dim=1)


def encode_pairs(lr_up, stable, generated):
    arrays = [lr_up[1:], lr_up[:-1], stable[1:], generated[1:], stable[:-1], generated[:-1]]
    return np.concatenate(arrays, axis=-1).transpose(0, 3, 1, 2).astype(np.float32)


@torch.inference_mode()
def predict_weights(model, inputs, device):
    # No spatial smoothing, whitelist, gain-probability multiplier or GT.
    # A per-pixel map is held fixed over the seven-frame clip; average scores,
    # not selected weights. This remains a fixed-image-coordinate limitation.
    tensor = torch.as_tensor(inputs, device=device, dtype=torch.float32)
    scores = model(tensor).mean(0).cpu().numpy()
    return WEIGHTS[scores.argmax(0)]

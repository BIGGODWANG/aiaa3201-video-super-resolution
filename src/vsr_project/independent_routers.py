"""Independent single-metric score networks and arithmetic weight averaging."""
import numpy as np
from torch import nn

WEIGHTS=np.array([0,.5,1],np.float32)


class SingleMetricRouter(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(19,24,3,2,1),nn.SiLU(),nn.Conv2d(24,48,3,2,1),nn.SiLU(),
            nn.Conv2d(48,64,3,2,1),nn.SiLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,3))
    def forward(self,x):return self.net(x)


def choose(scores):
    scores=scores.copy();scores[:,0]=0
    return np.argmax(scores,axis=1)


def average_weight_maps(spatial,temporal):
    if spatial.shape!=temporal.shape:raise ValueError('Weight maps must have identical shape')
    return (spatial+temporal)/2

"""Direct reference-weight supervision, with shared stride-one output convolutions."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .dense_routers import WEIGHTS


def block(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a,b,3,stride,1),nn.SiLU(),nn.Conv2d(b,b,3,1,1),nn.SiLU())


class DirectWeightRouter(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc0=block(18,16)
        self.enc1=block(16,24,2)
        self.enc2=block(24,32,2)
        self.context=nn.Sequential(*[layer for d in [1,2,4,8,16]
            for layer in [nn.Conv2d(32,32,3,padding=d,dilation=d),nn.SiLU()]])
        self.dec1=block(32+24,24)
        self.dec0=block(24+16,16)
        self.head=nn.Conv2d(16,1,1)

    def forward(self,x):
        a=self.enc0(x);b=self.enc1(a);c=self.enc2(b)
        c=c+self.context(c)
        b=self.dec1(torch.cat([F.interpolate(c,size=b.shape[-2:],mode='bilinear',align_corners=False),b],1))
        a=self.dec0(torch.cat([F.interpolate(b,size=a.shape[-2:],mode='bilinear',align_corners=False),a],1))
        return self.head(a).sigmoid()


def reference_weights(scores,axis):
    """Direct targets from float32 candidate distances, not regressed gains."""
    if scores.ndim!=4 or scores.shape[:2]!=(2,11):
        raise ValueError('Expected two metrics and eleven candidate-distance maps')
    if not np.isfinite(scores).all():raise ValueError('Non-finite reference distances')
    return WEIGHTS[scores[axis].argmin(0)]


@torch.inference_mode()
def predict_direct(model,inputs,device,quantize=True):
    # Pair-wise batching bounds memory for full-resolution course frames.
    total=None
    for i in range(len(inputs)):
        tensor=torch.as_tensor(inputs[i:i+1],device=device,dtype=torch.float32)
        value=model(tensor)[0,0].cpu().numpy()
        total=value if total is None else total+value
    weight=np.clip(total/len(inputs),0,1)
    return (np.rint(weight*10)/10).astype(np.float32) if quantize else weight

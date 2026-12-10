"""Frozen VGG disagreement routing between BasicVSR++ and TecoGAN."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

def normalized_disagreement(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if a.shape != b.shape or a.ndim != 4:
        raise ValueError('Features must have matching NCHW shapes')
    # Equivalent to 1-cosine for nonzero vectors, and zero for two zero vectors.
    na, nb = F.normalize(a, dim=1, eps=1e-8), F.normalize(b, dim=1, eps=1e-8)
    return (0.5 * (na-nb).square().sum(1, keepdim=True)).clamp(0,1)

def disagreement_weight(distance: torch.Tensor, tau: float = .1) -> torch.Tensor:
    if tau <= 0:
        raise ValueError('tau must be positive')
    return distance.clamp(0,1) / (distance.clamp(0,1) + tau)

class VGGDisagreement(nn.Module):
    def __init__(self, features: nn.Module, tau: float = .1):
        super().__init__()
        if tau <= 0:raise ValueError('tau must be positive')
        self.features=features.requires_grad_(False).eval();self.tau=tau
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None])
        self.eval()

    def train(self,mode=True):
        return super().train(False)

    @classmethod
    def from_checkpoint(cls,path: str | Path,device: torch.device,tau: float=.1):
        from torchvision.models.vgg import make_layers
        # VGG16 through relu3_3 (inclusive), no unused classifier allocation.
        features=make_layers([64,64,'M',128,128,'M',256,256,256])
        state=torch.load(path,map_location='cpu',weights_only=True)
        features.load_state_dict(state,strict=True)
        return cls(features,tau).to(device)

    @torch.inference_mode()
    def distance(self,fidelity:torch.Tensor,generative:torch.Tensor):
        if fidelity.shape!=generative.shape or fidelity.ndim!=4 or fidelity.shape[1]!=3:
            raise ValueError('Expert outputs must have matching N3HW shapes')
        a=self.features((fidelity.float()-self.mean)/self.std)
        b=self.features((generative.float()-self.mean)/self.std)
        return F.interpolate(normalized_disagreement(a,b),size=fidelity.shape[-2:],mode='bilinear',align_corners=False)

    @torch.inference_mode()
    def forward(self,fidelity:torch.Tensor,generative:torch.Tensor):
        # Historical soft variant retained for reproducibility only.
        distance=self.distance(fidelity,generative)
        weight=disagreement_weight(distance,self.tau)
        fused=fidelity*(1-weight)+generative*weight
        return fused,{'distance':distance,'tecogan_weight':weight}


@torch.inference_mode()
def hard_route(fidelity,generative,distance,threshold=.1,eligible=None,protected=None):
    """Copy every RGB pixel exactly from one expert; ties stay with fidelity."""
    if not 0<=threshold<=1:raise ValueError('threshold must be in [0,1]')
    if fidelity.shape!=generative.shape or fidelity.ndim!=4 or fidelity.shape[1]!=3:
        raise ValueError('Expert outputs must have matching N3HW shapes')
    expected=(fidelity.shape[0],1,*fidelity.shape[-2:])
    if distance.shape!=expected:raise ValueError('Distance must be N1HW at HR size')
    if not torch.isfinite(distance).all():raise ValueError('Distance must be finite')
    select=distance>threshold
    if eligible is not None:
        if eligible.shape!=expected:raise ValueError('Eligibility must match distance')
        select=select & (eligible>0)
    if protected is not None:
        if protected.shape!=expected:raise ValueError('Protection must match distance')
        select=select & ~(protected>0)
    return torch.where(select,generative,fidelity),select

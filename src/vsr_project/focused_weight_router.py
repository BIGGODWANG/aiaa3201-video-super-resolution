"""Direct weight learning with high-reference-weight emphasis and temporal feature fusion."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .direct_weight_router import DirectWeightRouter,block,predict_direct


def temporal_inputs(x):
    low=x[:,:3]-x[:,3:6]
    stable=x[:,6:9]-x[:,12:15]
    generated=x[:,9:12]-x[:,15:18]
    return torch.cat([x,low,stable,generated,(generated-stable).abs()],1)


class TemporalWeightRouter(nn.Module):
    clipwise=True

    def __init__(self):
        super().__init__()
        self.enc0=block(30,16);self.enc1=block(16,24,2);self.enc2=block(24,32,2)
        self.context=nn.Sequential(*[layer for d in [1,2,4,8,16]
            for layer in [nn.Conv2d(32,32,3,padding=d,dilation=d),nn.SiLU()]])
        self.time=nn.Sequential(nn.Conv3d(32,32,3,padding=1),nn.SiLU(),nn.Conv3d(32,32,3,padding=1),nn.SiLU())
        self.attention=nn.Conv3d(32,1,1)
        self.dec1=block(32+24,24);self.dec0=block(24+16,16);self.head=nn.Conv2d(16,1,1)

    def forward(self,x):
        # Leading dimension is ordered adjacent pairs of ONE clip, not shuffled clips.
        if x.ndim!=4 or x.shape[1]!=18 or len(x)<2:
            raise ValueError('Expected ordered adjacent-pair inputs [T>=2,18,H,W]')
        a=self.enc0(temporal_inputs(x));b=self.enc1(a);c=self.enc2(b)
        c=c+self.context(c)
        temporal=c.permute(1,0,2,3)[None]
        temporal=temporal+self.time(temporal)
        attention=self.attention(temporal).softmax(2)[0,0][:,None]
        c=(temporal[0].permute(1,0,2,3)*attention).sum(0,keepdim=True)
        def pool(feature):
            weights=F.interpolate(attention,size=feature.shape[-2:],mode='bilinear',align_corners=False)
            return (feature*weights).sum(0,keepdim=True)
        b=pool(b);a=pool(a)
        b=self.dec1(torch.cat([F.interpolate(c,size=b.shape[-2:],mode='bilinear',align_corners=False),b],1))
        a=self.dec0(torch.cat([F.interpolate(b,size=a.shape[-2:],mode='bilinear',align_corners=False),a],1))
        return self.head(a).sigmoid()


def make_router(name):return DirectWeightRouter() if name=='lpips' else TemporalWeightRouter()


def focused_loss(pred,target):
    pred=pred[4:-4,4:-4];target=target[4:-4,4:-4]
    importance=1+2*target
    point=(F.smooth_l1_loss(pred,target,beta=.05,reduction='none')*importance).sum()/importance.sum()
    detail=pred.new_zeros(())
    for scale in [1,2,4]:
        a=F.avg_pool2d(pred[None,None],scale);b=F.avg_pool2d(target[None,None],scale)
        detail=detail+((a[...,1:]-a[...,:-1])-(b[...,1:]-b[...,:-1])).abs().mean()
        detail=detail+((a[...,1:,:]-a[...,:-1,:])-(b[...,1:,:]-b[...,:-1,:])).abs().mean()
    return point+.25*detail/6


def reference_separation_loss(pred,target):
    """Uniformly increasing every weight cannot satisfy this within-image constraint."""
    p=pred[4:-4,4:-4];y=target[4:-4,4:-4];high=y>=.7;low=y<=.1
    if not high.any() or not low.any():return p.new_zeros(())
    return F.relu(.5-(p[high].mean()-p[low].mean()))


@torch.inference_mode()
def predict_focused(model,inputs,device,quantize=True):
    if not getattr(model,'clipwise',False):return predict_direct(model,inputs,device,quantize)
    x=torch.as_tensor(inputs,device=device,dtype=torch.float32)
    w=model(x)[0,0].cpu().numpy()
    return np.rint(np.clip(w,0,1)*10)/10 if quantize else w

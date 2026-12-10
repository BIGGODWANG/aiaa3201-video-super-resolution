"""GT-free patch routing with separate perceptual and temporal benefit predictions."""
import cv2
import numpy as np
import torch
from torch import nn

CANDIDATES=np.array([0,.25,.5,.75,1],np.float32)


class PerceptualRouter(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(19,24,3,2,1),nn.SiLU(),
            nn.Conv2d(24,48,3,2,1),nn.SiLU(),nn.Conv2d(48,64,3,2,1),nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,10))
    def forward(self,x):return self.net(x).reshape(-1,2,5)


def encode_patch(current_lr,previous_lr,stable,generated,previous_stable,previous_generated,previous_weight):
    images=[stable,generated,previous_stable,previous_generated,current_lr,previous_lr]
    channels=[cv2.resize(image,(32,32),interpolation=cv2.INTER_AREA).transpose(2,0,1) for image in images]
    weight=cv2.resize(np.asarray(previous_weight,np.float32),(32,32),interpolation=cv2.INTER_AREA)
    return np.uint8(np.clip(np.concatenate(channels+[weight[None]],axis=0)*255+.5,0,255))


def select_weights(prediction,fixed_half=False,margin=.02,valid_indices=None):
    """Both predicted relative gains must exceed margin; never sum away a predicted loss."""
    scores=prediction.min(axis=1)
    allowed=np.ones(5,bool)
    allowed[0]=False
    if valid_indices is not None:
        allowed[:]=False;allowed[valid_indices]=True;allowed[0]=False
    if fixed_half:allowed[:]=False;allowed[2]=True
    scores=np.where(allowed[None] & (scores>margin),scores,-np.inf)
    idx=np.argmax(scores,axis=1)
    idx[~np.isfinite(scores.max(axis=1))]=0
    return idx,CANDIDATES[idx]


@torch.inference_mode()
def route_sequence(model,lr,stable,generated,device,fixed_half=False,margin=.02,clip_constant=False):
    """Nonoverlapping patches, no semantic masks or spatial/temporal weight smoothing."""
    n,h,w,_=stable.shape
    ys=np.linspace(0,h,int(np.ceil(h/64))+1,dtype=int)
    xs=np.linspace(0,w,int(np.ceil(w/64))+1,dtype=int)
    low_up=np.stack([cv2.resize(f,(w,h)) for f in lr])
    if clip_constant:
        positions=[(y0,y1,x0,x1) for y0,y1 in zip(ys[:-1],ys[1:]) for x0,x1 in zip(xs[:-1],xs[1:])]
        predictions=[]
        for i in range(1,n):
            encoded=[]
            for y0,y1,x0,x1 in positions:
                cut=lambda image:image[y0:y1,x0:x1]
                encoded.append(encode_patch(*[cut(image) for image in [low_up[i],low_up[i-1],stable[i],generated[i],stable[i-1],generated[i-1]]],np.zeros((y1-y0,x1-x0),np.float32)))
            predictions.append(model(torch.from_numpy(np.stack(encoded)).to(device).float()/255).cpu().numpy())
        _,chosen=select_weights(np.mean(predictions,axis=0),fixed_half,margin,valid_indices=[0,2,4])
        weight=np.zeros((h,w),np.float32)
        for value,(y0,y1,x0,x1) in zip(chosen,positions):weight[y0:y1,x0:x1]=value
        weights=np.repeat(weight[None],n,axis=0)
        return stable+weights[...,None]*(generated-stable),weights
    weights=[];outputs=[];previous=np.zeros((h,w),np.float32)
    for i in range(n):
        before=max(i-1,0);encoded=[];positions=[]
        for y0,y1 in zip(ys[:-1],ys[1:]):
            for x0,x1 in zip(xs[:-1],xs[1:]):
                cut=lambda image:image[y0:y1,x0:x1]
                encoded.append(encode_patch(*[cut(image) for image in [low_up[i],low_up[before],stable[i],generated[i],stable[before],generated[before]]],cut(previous)))
                positions.append((y0,y1,x0,x1))
        prediction=model(torch.from_numpy(np.stack(encoded)).to(device).float()/255).cpu().numpy()
        _,chosen=select_weights(prediction,fixed_half,margin)
        weight=np.zeros((h,w),np.float32)
        for value,(y0,y1,x0,x1) in zip(chosen,positions):weight[y0:y1,x0:x1]=value
        outputs.append(stable[i]+weight[...,None]*(generated[i]-stable[i]));weights.append(weight)
        previous=weight
    return np.stack(outputs),np.stack(weights)

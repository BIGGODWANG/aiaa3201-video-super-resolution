"""Inference-only dropout sensitivity and common semantic gating."""
from contextlib import contextmanager
import numpy as np
import torch
from torch.nn import functional as F

@contextmanager
def inference_dropout(model,p=.1,block_index=7):
    if not 0<=p<1:raise ValueError('dropout probability must be in [0,1)')
    if model.training:raise ValueError('Keep the pretrained model in eval mode')
    block=model.generator.resblocks[block_index]
    handle=block.register_forward_hook(lambda module,args,out:F.dropout2d(out,p=p,training=True))
    try:yield
    finally:handle.remove()

@torch.inference_mode()
def raw_sequence(model,frames,device,warmup_frames=5):
    warmup=min(max(warmup_frames,0),len(frames)-1)
    x=torch.from_numpy(frames.transpose(0,3,1,2)).to(device)
    prev_lr=prev_sr=None;outputs=[]
    for pos,i in enumerate(list(range(warmup,0,-1))+list(range(len(frames)))):
        current=x[i:i+1]
        with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=False):
            raw=model.step(current,prev_lr,prev_sr)
        if pos>=warmup:outputs.append(raw[0].permute(1,2,0).float().cpu().numpy())
        prev_lr,prev_sr=current,raw
    return np.stack(outputs)

def mc_prediction_variance(model,frames,device,samples=8,p=.1,seed=20261210):
    if samples<2:raise ValueError('At least two MC samples required')
    devices=[device.index if device.index is not None else torch.cuda.current_device()] if device.type=='cuda' else []
    mean=m2=None;ranges=[]
    with torch.random.fork_rng(devices=devices), inference_dropout(model,p):
        for i in range(samples):
            torch.manual_seed(seed+i)
            if device.type=='cuda':torch.cuda.manual_seed(seed+i)
            prediction=raw_sequence(model,frames,device).astype(np.float64)
            if not np.isfinite(prediction).all():raise ValueError('Nonfinite MC trajectory')
            ranges.append([float(prediction.min()),float(prediction.max())])
            if mean is None:mean=prediction.copy();m2=np.zeros_like(mean)
            else:
                delta=prediction-mean;mean+=delta/(i+1);m2+=delta*(prediction-mean)
    variance=(m2/(samples-1)).mean(axis=-1).clip(0).astype(np.float32)
    return mean.astype(np.float32),variance,ranges

def variance_weight(variance,tau=.001):
    if tau<=0:raise ValueError('tau must be positive')
    return (tau/(tau+np.maximum(variance,0))).astype(np.float32)

def semantic_blend(stable,generative,weight,eligible,protected):
    alpha=np.clip(weight,0,1)*np.clip(eligible,0,1)
    alpha=np.where(protected>0,0,alpha).astype(np.float32)
    fused=stable*(1-alpha[...,None])+generative*alpha[...,None]
    # Explicit copy also guarantees exact PP values in every detected protected pixel.
    fused=np.where((protected>0)[...,None],stable,fused)
    return fused.astype(np.float32),alpha

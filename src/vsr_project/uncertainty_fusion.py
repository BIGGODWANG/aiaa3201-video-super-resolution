"""Supervised pixel-risk estimates and calibrated benefit gating, with no test GT input."""
import cv2
import numpy as np
import torch
from torch import nn

FEATURE_NAMES = ['luma', 'gradient', 'texture', 'expert_disagreement', 'gradient_disagreement',
                 'stable_cycle', 'generative_cycle', 'input_highpass', 'motion_residual', 'motion_magnitude']


def mean_filter(x, size=7):
    return cv2.boxFilter(x, -1, (size, size), normalize=True)


def gray(x):
    return cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)


def feature_map(lr, stable, perceptual, previous_lr=None):
    h, w = stable.shape[:2]
    s, p = gray(stable), gray(perceptual)
    grad_s = np.hypot(cv2.Sobel(s, cv2.CV_32F, 1, 0), cv2.Sobel(s, cv2.CV_32F, 0, 1))
    grad_p = np.hypot(cv2.Sobel(p, cv2.CV_32F, 1, 0), cv2.Sobel(p, cv2.CV_32F, 0, 1))
    def cycle(frame):
        residual = np.mean(np.abs(cv2.resize(frame, (lr.shape[1], lr.shape[0]), interpolation=cv2.INTER_AREA)-lr), 2)
        return cv2.resize(residual, (w, h))
    luma_lr = gray(lr)
    noise = cv2.resize(mean_filter(np.abs(luma_lr-cv2.GaussianBlur(luma_lr, (0, 0), .8)), 5), (w,h))
    temporal, magnitude, backward_flow = np.zeros((h,w), np.float32), np.zeros((h,w),np.float32), None
    if previous_lr is not None:
        prev, curr = np.uint8(gray(previous_lr)*255), np.uint8(luma_lr*255)
        flow = (np.zeros((*lr.shape[:2],2),np.float32) if np.array_equal(lr,previous_lr)
                else cv2.calcOpticalFlowFarneback(curr, prev, None, .5, 3, 15, 3, 5, 1.2, 0))
        yy, xx = np.mgrid[:lr.shape[0], :lr.shape[1]].astype(np.float32)
        warped = cv2.remap(gray(previous_lr), xx+flow[...,0], yy+flow[...,1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        temporal = cv2.resize(np.abs(warped-luma_lr),(w,h))
        magnitude = cv2.resize(np.linalg.norm(flow,axis=2)/max(lr.shape[:2]),(w,h))
        backward_flow = cv2.resize(flow,(w,h))*np.array([w/lr.shape[1],h/lr.shape[0]],np.float32)
    features = np.stack([s, grad_s, np.abs(cv2.Laplacian(s,cv2.CV_32F)),
                         mean_filter(np.mean(np.abs(stable-perceptual),2)), np.abs(grad_s-grad_p),
                         cycle(stable),cycle(perceptual),noise,temporal,magnitude],2)
    return np.clip(features,0,4).astype(np.float32), backward_flow


class RiskGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(len(FEATURE_NAMES),48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,4))
        self.register_buffer('feature_mean',torch.zeros(len(FEATURE_NAMES)))
        self.register_buffer('feature_std',torch.ones(len(FEATURE_NAMES)))
        self.register_buffer('temperature',torch.ones(()))
        self.register_buffer('calibration_bias',torch.zeros(()))

    def forward(self, features):
        return self.net((features-self.feature_mean)/self.feature_std.clamp_min(1e-5))


def training_targets(stable, perceptual, gt):
    # Local conditional risk and local least-squares fusion target; GT is training-only.
    es=mean_filter(np.mean((stable-gt)**2,2))
    ep=mean_filter(np.mean((perceptual-gt)**2,2))
    delta=perceptual-stable
    alpha=np.clip(-mean_filter(np.mean((stable-gt)*delta,2))/(mean_filter(np.mean(delta**2,2))+1e-8),0,1)
    return np.stack([np.log(es+1e-7),np.log(ep+1e-7),(ep<es).astype(np.float32),alpha],2)


class CalibratedFusion:
    def __init__(self, checkpoint, device, semantic_regions):
        self.device,self.semantic= device,semantic_regions
        self.model=RiskGate().to(device)
        state=torch.load(checkpoint,map_location=device,weights_only=True)
        state.setdefault('calibration_bias',torch.zeros(()))
        self.model.load_state_dict(state)
        self.model.eval()

    @torch.inference_mode()
    def frame(self, lr, stable, perceptual, previous_lr=None, previous_weight=None,
              semantic=True, temporal=True):
        features,flow=feature_map(lr,stable,perceptual,previous_lr)
        tensor=torch.from_numpy(features.reshape(-1,len(FEATURE_NAMES))).to(self.device)
        prediction=self.model(tensor).reshape(*stable.shape[:2],4)
        risks=prediction[...,:2].clamp(-16,0).exp().cpu().numpy()
        probability=(prediction[...,2]/self.model.temperature.clamp_min(.05)+self.model.calibration_bias).sigmoid().cpu().numpy()
        alpha=prediction[...,3].sigmoid().cpu().numpy()
        regions=self.semantic(stable)
        # A calibrated beneficial-expert probability is necessary, not sufficient.
        weight=alpha * np.clip((probability-.5)*2,0,1)
        if semantic:
            weight*=regions['eligible']
        weight=cv2.GaussianBlur(weight,(0,0),1.2)
        if temporal and previous_weight is not None and flow is not None:
            yy,xx=np.mgrid[:weight.shape[0],:weight.shape[1]].astype(np.float32)
            warped=cv2.remap(previous_weight,xx+flow[...,0],yy+flow[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
            reliability=np.exp(-20*features[...,8])
            weight=(1-.6*reliability)*weight+.6*reliability*warped
        # Hard safety constraint after smoothing: no generation inside protected regions.
        if semantic:
            weight*=regions['eligible']>0
            weight[regions['protected']>0]=0
        weight=np.clip(weight,0,1).astype(np.float32)
        fused=np.clip(stable+weight[...,None]*(perceptual-stable),0,1).astype(np.float32)
        return fused,{'weight':weight,'probability':probability,'stable_risk':risks[...,0],
                      'generative_risk':risks[...,1],**regions}

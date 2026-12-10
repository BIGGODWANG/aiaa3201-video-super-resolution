"""Train only on Night Flight; calibrate on a temporally separated Night Flight block."""
import os
os.environ.setdefault('USE_TF','0')
import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from vsr_project.basicvsr_pp import load_basicvsr_pp, infer_basicvsr_pp
from vsr_project.realesrgan import load_realesrgan, infer_realesrgan
from vsr_project.uncertainty_fusion import RiskGate, feature_map, training_targets


def degrade(lr, rng, mode):
    if mode=='clean':
        return lr.copy()
    # One blur/noise/JPEG configuration shared by a clip; independent noise per frame.
    sigma=float(rng.uniform(.4,1.2)); noise=float(rng.uniform(4,16))/255; quality=int(rng.integers(50,91))
    frames=[]
    for image in lr:
        blurred=cv2.GaussianBlur(image,(0,0),sigma)
        noisy=np.clip(blurred+rng.normal(0,noise,blurred.shape),0,1)
        ok,encoded=cv2.imencode('.jpg',np.uint8(noisy*255+.5),[cv2.IMWRITE_JPEG_QUALITY,quality])
        if not ok:raise ValueError('JPEG encoding failed')
        frames.append(cv2.imdecode(encoded,cv2.IMREAD_COLOR).astype(np.float32)/255)
    return np.stack(frames)


def calibration_metrics(logits, targets):
    p=logits.sigmoid().cpu().numpy(); y=targets.cpu().numpy()
    ece=0.
    for lo in np.linspace(0,.9,10):
        inside=(p>=lo)&(p<lo+.1 if lo<.9 else p<=1)
        if inside.any():ece+=inside.mean()*abs(p[inside].mean()-y[inside].mean())
    return {'brier':float(np.mean((p-y)**2)),'ece_10_bins':float(ece),'positive_fraction':float(y.mean())}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('results/part3_complete/training'))
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(20261205);np.random.seed(20261205);torch.set_num_threads(4);cv2.setNumThreads(2)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cache=args.output/'samples.npz'
    # Freeze split and stress test protocol before generating any test predictions.
    manifest={'seed':20261205,'train_source':'Xiph Night Flight archive','train_clips_starts':list(range(0,98,7)),
              'calibration_clip_starts':list(range(140,182,7)),'frames_per_clip':7,'train_hr_size':[448,336],
              'train_variants':['clean','degraded_seeded_once','degraded_seeded_twice'],
              'test_data':['REDS4','Vimeo reserved for later validation'],
              'test_stress':{'blur_sigma':.8,'noise_std':8/255,'jpeg_quality':70,'seed':20261206},
              'selection_rule':'fixed learned gate; report clean and stress results separately; no test tuning',
              'training_limitations':'one independent training video; no formal claim of broad calibration',
              'source_archive_sha256':hashlib.file_digest(open('data/night_flight-640-jpg.tar.gz','rb'),'sha256').hexdigest()}
    (args.output/'protocol.json').write_text(json.dumps(manifest,indent=2))
    if not cache.exists():
        pp=load_basicvsr_pp('checkpoints/basicvsr_plusplus_reds4.pth',device)
        gan=load_realesrgan('checkpoints/RealESRGAN_x4plus.pth',device)
        rng=np.random.default_rng(20261205)
        partitions={}
        with tarfile.open('data/night_flight-640-jpg.tar.gz') as archive:
            members=sorted([m for m in archive.getmembers() if m.name.lower().endswith('.jpg')],key=lambda m:m.name)
            for split,starts in [('train',manifest['train_clips_starts']),('calibration',manifest['calibration_clip_starts'])]:
                xs,ys=[],[]
                for start in starts:
                    gt=[]
                    for member in members[start:start+7]:
                        b=cv2.imdecode(np.frombuffer(archive.extractfile(member).read(),np.uint8),cv2.IMREAD_COLOR)
                        gt.append(cv2.resize(cv2.cvtColor(b,cv2.COLOR_BGR2RGB),(448,336),interpolation=cv2.INTER_AREA).astype(np.float32)/255)
                    gt=np.stack(gt); clean=np.stack([cv2.resize(g,(112,84),interpolation=cv2.INTER_CUBIC) for g in gt])
                    for mode in ['clean','degraded','degraded']:
                        lr=degrade(clean,rng,mode)
                        stable=infer_basicvsr_pp(pp,lr,device)
                        perceptual=infer_realesrgan(gan,lr,device,use_amp=False)
                        for i in [1,3,5]:
                            x,_=feature_map(lr[i],stable[i],perceptual[i],lr[i-1]);y=training_targets(stable[i],perceptual[i],gt[i])
                            x,y=x[8:-8,8:-8].reshape(-1,10),y[8:-8,8:-8].reshape(-1,4)
                            chosen=rng.choice(len(x),min(2500,len(x)),replace=False);xs.append(x[chosen]);ys.append(y[chosen])
                    print(f'{split} clip {start}: samples collected',flush=True)
                partitions[split+'_x']=np.concatenate(xs);partitions[split+'_y']=np.concatenate(ys)
        np.savez_compressed(cache,**partitions)
        del pp,gan;torch.cuda.empty_cache()
    data=np.load(cache);x=torch.from_numpy(data['train_x']).to(device);y=torch.from_numpy(data['train_y']).to(device)
    vx=torch.from_numpy(data['calibration_x']).to(device);vy=torch.from_numpy(data['calibration_y']).to(device)
    model=RiskGate().to(device);model.feature_mean.copy_(x.mean(0));model.feature_std.copy_(x.std(0).clamp_min(1e-4))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
    best=float('inf');best_state=None
    for step in range(1200):
        idx=torch.randint(len(x),(4096,),device=device);pred=model(x[idx]);target=y[idx]
        loss=F.mse_loss(pred[:,:2],target[:,:2])+F.binary_cross_entropy_with_logits(pred[:,2],target[:,2])+5*F.mse_loss(pred[:,3].sigmoid(),target[:,3])
        optimizer.zero_grad();loss.backward();optimizer.step()
        if (step+1)%100==0:
            with torch.no_grad():
                v=model(vx);vloss=F.mse_loss(v[:,:2],vy[:,:2])+F.binary_cross_entropy_with_logits(v[:,2],vy[:,2])+5*F.mse_loss(v[:,3].sigmoid(),vy[:,3])
                print(f'step {step+1}, train={loss.item():.4f}, calibration={vloss.item():.4f}',flush=True)
                if vloss.item()<best:
                    best=vloss.item();best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state)
    with torch.no_grad():
        pred=model(vx);before=calibration_metrics(pred[:,2],vy[:,2])
        temperatures=torch.linspace(.25,4,76,device=device)
        losses=[F.binary_cross_entropy_with_logits(pred[:,2]/t,vy[:,2]).item() for t in temperatures]
        model.temperature.copy_(temperatures[int(np.argmin(losses))])
        # Calibrate log-risk intercepts on the calibration block only.
        bias=(vy[:,:2]-pred[:,:2]).mean(0);model.net[-1].bias[:2].add_(bias)
        after=calibration_metrics(pred[:,2]/model.temperature,vy[:,2])
    checkpoint=Path('checkpoints/calibrated_risk_gate.pt');torch.save(model.cpu().state_dict(),checkpoint)
    report={'train_samples':len(x),'calibration_samples':len(vx),'temperature':float(model.temperature),
            'before_temperature':before,'after_temperature':after,'checkpoint':str(checkpoint),
            'checkpoint_sha256':hashlib.file_digest(checkpoint.open('rb'),'sha256').hexdigest(),
            'calibration_warning':'Temperature fitted on these calibration data; these metrics are not held-out test performance.'}
    (args.output/'calibration.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()

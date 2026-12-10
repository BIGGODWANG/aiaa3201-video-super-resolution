"""Second development iteration: independent Vid4 scene training and city calibration."""
import os
os.environ.setdefault('USE_TF','0')
import argparse,csv,hashlib,json,tarfile
from pathlib import Path
import cv2,numpy as np,torch
from torch.nn import functional as F
from vsr_project.basicvsr_pp import load_basicvsr_pp,infer_basicvsr_pp
from vsr_project.realesrgan import load_realesrgan,infer_realesrgan
from vsr_project.uncertainty_fusion import RiskGate,feature_map,training_targets
from train_risk_gate import degrade,calibration_metrics


def main():
    out=Path('results/part3_complete/training_v2');out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(20261207);torch.set_num_threads(4);cv2.setNumThreads(2);rng=np.random.default_rng(20261207)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    protocol={'iteration':2,'train_sequences':['calendar','foliage','walk'],'calibration_sequences':['city'],
              'training_archive':'data/testset_Vid4_gate_development.tar.gz','clip_starts':[0,14],
              'crop_hr':[448,256],'variants':['clean','clean','degraded'],
              'prior_development_findings':'Night Flight-only gate overconfident on first 14 REDS4 frames; these frames are development checks, not new held-out test.',
              'formal_reserved_frames':{'REDS4':[14,100]},'formal_stress':'unchanged sigma .8, noise 8/255, JPEG70',
              'selection':'train on independent videos, fit calibration on city; no fitting on REDS4',
              'archive_sha256':hashlib.file_digest(open('data/testset_Vid4_gate_development.tar.gz','rb'),'sha256').hexdigest()}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    cache=out/'samples.npz'
    if not cache.exists():
        pp=load_basicvsr_pp('checkpoints/basicvsr_plusplus_reds4.pth',device)
        gan=load_realesrgan('checkpoints/RealESRGAN_x4plus.pth',device)
        datasets={}
        with tarfile.open(protocol['training_archive']) as archive:
            members={m.name:m for m in archive.getmembers()}
            for split,sequences in [('train',protocol['train_sequences']),('calibration',protocol['calibration_sequences'])]:
                xs,ys=[],[]
                for sequence in sequences:
                    names=sorted(k for k in members if k.startswith('Vid4/BIx4/'+sequence+'/') and k.endswith('.png'))
                    for start in protocol['clip_starts']:
                        lr,gt=[],[]
                        for name in names[start:start+7]:
                            def decode(n):
                                b=cv2.imdecode(np.frombuffer(archive.extractfile(members[n]).read(),np.uint8),cv2.IMREAD_COLOR)
                                return cv2.cvtColor(b,cv2.COLOR_BGR2RGB).astype(np.float32)/255
                            l=decode(name);g=decode(name.replace('/BIx4/','/GT/'))
                            y=max(0,(l.shape[0]-64)//2);x=max(0,(l.shape[1]-112)//2)
                            lr.append(l[y:y+64,x:x+112]);gt.append(g[y*4:(y+64)*4,x*4:(x+112)*4])
                        lr,gt=np.stack(lr),np.stack(gt)
                        for mode in protocol['variants']:
                            inputs=degrade(lr,rng,mode);stable=infer_basicvsr_pp(pp,inputs,device)
                            perceptual=infer_realesrgan(gan,inputs,device,use_amp=False)
                            for i in [1,3,5]:
                                f,_=feature_map(inputs[i],stable[i],perceptual[i],inputs[i-1]);t=training_targets(stable[i],perceptual[i],gt[i])
                                f,t=f[8:-8,8:-8].reshape(-1,10),t[8:-8,8:-8].reshape(-1,4)
                                idx=rng.choice(len(f),2500,replace=False);xs.append(f[idx]);ys.append(t[idx])
                        print(f'{split}/{sequence}/{start} collected',flush=True)
                night=np.load('results/part3_complete/training/samples.npz');count=30000 if split=='train' else 10000
                chosen=rng.choice(len(night[split+'_x']),count,replace=False)
                datasets[split+'_x']=np.concatenate(xs+[night[split+'_x'][chosen]])
                datasets[split+'_y']=np.concatenate(ys+[night[split+'_y'][chosen]])
        np.savez_compressed(cache,**datasets);del pp,gan;torch.cuda.empty_cache()
    data=np.load(cache);x=torch.from_numpy(data['train_x']).to(device);y=torch.from_numpy(data['train_y']).to(device)
    vx=torch.from_numpy(data['calibration_x']).to(device);vy=torch.from_numpy(data['calibration_y']).to(device)
    m=RiskGate().to(device);m.feature_mean.copy_(x.mean(0));m.feature_std.copy_(x.std(0).clamp_min(1e-4))
    optimizer=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.001);best=float('inf');state=None
    for step in range(1600):
        idx=torch.randint(len(x),(4096,),device=device);p=m(x[idx]);t=y[idx]
        loss=F.mse_loss(p[:,:2],t[:,:2])+2*F.binary_cross_entropy_with_logits(p[:,2],t[:,2])+5*F.mse_loss(p[:,3].sigmoid(),t[:,3])
        optimizer.zero_grad();loss.backward();optimizer.step()
        if (step+1)%100==0:
            with torch.no_grad():
                p=m(vx);vl=F.mse_loss(p[:,:2],vy[:,:2])+2*F.binary_cross_entropy_with_logits(p[:,2],vy[:,2])+5*F.mse_loss(p[:,3].sigmoid(),vy[:,3])
                if vl.item()<best:best=vl.item();state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
                print(step+1,float(loss),float(vl),flush=True)
    m.load_state_dict(state)
    with torch.no_grad():p=m(vx).detach()
    before=calibration_metrics(p[:,2],vy[:,2])
    raw_scale=torch.tensor(0.,device=device,requires_grad=True);bias=torch.tensor(0.,device=device,requires_grad=True)
    opt=torch.optim.LBFGS([raw_scale,bias],lr=.5,max_iter=80)
    def closure():
        opt.zero_grad();loss=F.binary_cross_entropy_with_logits(p[:,2]*F.softplus(raw_scale)+bias,vy[:,2]);loss.backward();return loss
    opt.step(closure)
    with torch.no_grad():
        m.temperature.copy_(1/F.softplus(raw_scale));m.calibration_bias.copy_(bias)
        m.net[-1].bias[:2].add_((vy[:,:2]-p[:,:2]).mean(0))
    after=calibration_metrics(p[:,2]/m.temperature+m.calibration_bias,vy[:,2])
    checkpoint=Path('checkpoints/calibrated_risk_gate_v2.pt');torch.save(m.cpu().state_dict(),checkpoint)
    report={'train_samples':len(x),'calibration_samples':len(vx),'temperature':float(m.temperature),
            'bias':float(m.calibration_bias),'before':before,'after':after,
            'checkpoint_sha256':hashlib.file_digest(checkpoint.open('rb'),'sha256').hexdigest(),
            'warning':'Calibration fitted here; not held-out REDS4 performance.'}
    (out/'calibration.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()

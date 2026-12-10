"""Two independent CNNs: each trained and selected solely on its own metric."""
import os
os.environ.setdefault('USE_TF','0')
import json,hashlib
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from train_perceptual_router_clip import convert
from vsr_project.independent_routers import SingleMetricRouter,choose,WEIGHTS

ROOT=Path('results/independent_routers_v1')
def main():
    ROOT.mkdir(exist_ok=True);torch.set_num_threads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    source=Path('results/perceptual_router_v1/samples.npz');data=np.load(source)
    x,y=convert(data['train_x'],data['train_y']);vx,vy=convert(data['validation_x'],data['validation_y'])
    x=torch.from_numpy(x).to(device).float()/255;vx=torch.from_numpy(vx).to(device).float()/255
    protocol={'train_scenes':['coastguard','mobile','calendar','foliage','walk','night_flight'],
       'validation_scenes':['foreman'],'unseen_check_scenes':['akiyo','bus'],
       'check_exclusions':['no training','no checkpoint selection','no threshold fitting'],
       'previous_checks_not_used_for_selection':['container','city','REDS4'],
       'candidate_weights':[0,.5,1],'combination':'arithmetic mean of two independently selected weights',
       'training':'each independent CNN only fits its own metric gains; no shared parameters or joint acceptance gate',
       'selection':'each checkpoint independently maximizes its own true metric gain on foreman validation',
       'clip_constant':True,'spatial_whitelist':False,'smoothing':False,'source_cache_sha256':hashlib.file_digest(source.open('rb'),'sha256').hexdigest(),
       'acceptance_predeclared':{'require_both_metrics_better_than_PP_each_condition':True,
          'require_both_metrics_better_than_uniform50_each_condition':True,
          'require_both_metrics_better_than_shuffled_average_each_condition':True,
          'allow_broad_generalization_claim_from_two_scenes':False},
       'limits':'patch score regression from six train scenes; seven-frame fixed-location patches; no PSNR/SSIM optimization'}
    (ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    records={}
    for axis,name in enumerate(['lpips','temporal']):
        torch.manual_seed(20261220+axis)
        target=torch.from_numpy(y[:,axis][:,[0,2,4]]).to(device)
        valid=vy[:,axis][:,[0,2,4]]
        model=SingleMetricRouter().to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
        best=-float('inf');state=None;history=[]
        for step in range(1500):
            model.train();idx=torch.randint(len(x),(96,),device=device)
            loss=F.smooth_l1_loss(model(x[idx]),target[idx],beta=.05)
            optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step()
            if (step+1)%100==0:
                model.eval()
                with torch.inference_mode():p=torch.cat([model(vx[i:i+128]) for i in range(0,len(vx),128)]).cpu().numpy()
                indices=choose(p);actual=valid[np.arange(len(indices)),indices]
                score=float(actual.mean());history.append({'step':step+1,'loss':float(loss.detach()),'own_validation_gain':score,'mean_weight':float(WEIGHTS[indices].mean())})
                if score>best:best=score;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        checkpoint=Path('checkpoints')/f'independent_{name}_router_v1.pt'
        torch.save({'state_dict':state,'metric':name,'protocol':protocol},checkpoint)
        records[name]={'train_samples':len(x),'validation_samples':len(vx),'history':history,'best_validation_gain':best,
            'checkpoint_sha256':hashlib.file_digest(checkpoint.open('rb'),'sha256').hexdigest()}
        (ROOT/'training.json').write_text(json.dumps(records,indent=2));print(name,'trained; validation gain',best,flush=True)


if __name__=='__main__':main()

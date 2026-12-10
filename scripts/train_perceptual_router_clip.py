"""Clip-constant routing trained only from diagonal same-weight temporal metric targets."""
import os
os.environ.setdefault('USE_TF','0')
import json,hashlib
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from vsr_project.perceptual_router import PerceptualRouter,select_weights

ROOT=Path('results/perceptual_router_clip_v2')


def convert(x,y):
    # Generator order per pair: 12 patches at previous w=0, then .5, then 1.
    assert len(x)%36==0
    x=x.reshape(-1,3,12,19,32,32);y=y.reshape(-1,3,12,2,5)
    data=x[:,0].reshape(-1,19,32,32)
    target=np.zeros((len(data),2,5),np.float32)
    for u,index in enumerate([0,2,4]):
        target[:,:,index]=y[:,u,:,:,index].reshape(-1,2)
    # Bounded symmetric relative reductions avoid near-zero temporal denominators dominating.
    target=target/(2-target)
    assert np.isfinite(target).all() and np.max(np.abs(target))<=1.00001
    assert np.max(np.abs(target[:,:,0]))<1e-5
    return data,target


def report(model,x,y):
    with torch.inference_mode():p=torch.cat([model(x[i:i+128]) for i in range(0,len(x),128)]).cpu().numpy()
    target=y.cpu().numpy();out={}
    for half in [False,True]:
        indices,_=select_weights(p,half,margin=.01,valid_indices=[0,2,4])
        truth=target[np.arange(len(indices)),:,indices];active=indices>0
        out['half' if half else 'multi']={'balanced_gain':float(truth.min(axis=1).mean()),
           'spatial_gain':float(truth[:,0].mean()),'temporal_gain':float(truth[:,1].mean()),
           'selected_fraction':float(active.mean()),'both_improve_selected':float((truth[active].min(axis=1)>0).mean()) if active.any() else 0}
    return out


def main():
    ROOT.mkdir(exist_ok=True);torch.manual_seed(20261211);torch.set_num_threads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    source=Path('results/perceptual_router_v1/samples.npz');data=np.load(source)
    x,y=convert(data['train_x'],data['train_y']);vx,vy=convert(data['validation_x'],data['validation_y'])
    x=torch.from_numpy(x).to(device).float()/255;y=torch.from_numpy(y).to(device)
    vx=torch.from_numpy(vx).to(device).float()/255;vy=torch.from_numpy(vy).to(device)
    protocol=json.loads(Path('results/perceptual_router_v1/protocol.json').read_text())
    protocol.update(clip_constant=True,margin=.01,steps=1500,candidate_weights=[0,.5,1],
        previous_weights='same candidate on both adjacent frames',
        target_normalization='(baseline-candidate)/(baseline+candidate+epsilon), epsilon spatial=.06 temporal=.02',
        inference_rule='mean predicted gains over six adjacent pairs per patch; require both >.01; fixed weight for whole seven-frame clip',
        source_samples_sha256=hashlib.file_digest(source.open('rb'),'sha256').hexdigest(),
        seed=20261211,selection_criterion='validation mean minimum of two gains; no test use')
    (ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    model=PerceptualRouter().to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    best=-float('inf');state=None;history=[]
    for step in range(1500):
        model.train();idx=torch.randint(len(x),(96,),device=device)
        loss=F.smooth_l1_loss(model(x[idx])[:,:,[0,2,4]],y[idx][:,:,[0,2,4]],beta=.05)
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
        if (step+1)%100==0:
            model.eval();scores=report(model,vx,vy);history.append({'step':step+1,'loss':float(loss.detach()),**scores})
            print(history[-1],flush=True)
            score=scores['multi']['balanced_gain']
            if score>best:best=score;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    assert state is not None
    checkpoint=Path('checkpoints/perceptual_router_clip_v2.pt');torch.save({'state_dict':state,'protocol':protocol},checkpoint)
    (ROOT/'training.json').write_text(json.dumps({'train_samples':len(x),'validation_samples':len(vx),'history':history,
       'checkpoint_sha256':hashlib.file_digest(checkpoint.open('rb'),'sha256').hexdigest(),'best_validation_score':best,
       'limits':'foreman validation was used for model selection; not an independent test result'},indent=2))


if __name__=='__main__':main()

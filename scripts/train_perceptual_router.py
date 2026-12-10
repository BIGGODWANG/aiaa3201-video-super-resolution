"""Train patch score predictor using only LPIPS and temporal LPIPS error as supervision."""
import os
os.environ.setdefault('USE_TF','0')
import json,tarfile,hashlib,time
from pathlib import Path
import cv2,numpy as np,torch
from torch.nn import functional as F
from vsr_project.basicvsr_pp import load_basicvsr_pp,infer_basicvsr_pp
from vsr_project.realesrgan import load_realesrgan,infer_realesrgan
from vsr_project.perceptual_metrics import LPIPSEvaluator
from vsr_project.perceptual_router import PerceptualRouter,CANDIDATES,encode_patch,select_weights
from evaluate_complete_fusion import stress

ROOT=Path('results/perceptual_router_v1')


def y4m_frames(path):
    frames=[]
    with path.open('rb') as f:
        header=f.readline().decode();assert 'W352' in header and 'H288' in header and ('C420' in header or ' C' not in header)
        while marker:=f.readline():
            assert marker.startswith(b'FRAME')
            raw=f.read(352*288*3//2)
            if len(raw)!=352*288*3//2:raise ValueError('Truncated Y4M')
            frames.append(cv2.cvtColor(np.frombuffer(raw,np.uint8).reshape(432,352),cv2.COLOR_YUV2RGB_I420).astype(np.float32)/255)
    return frames


def clips():
    for scene,split in [('coastguard','train'),('mobile','train'),('foreman','validation')]:
        frames=y4m_frames(Path('data/perceptual_router')/(scene+'_cif.y4m'))
        for start in [0,70,140]:
            gt=np.stack(frames[start:start+7]);lr=np.stack([cv2.resize(g,(88,72),interpolation=cv2.INTER_CUBIC) for g in gt])
            yield scene,split,start,lr,gt
    with tarfile.open('data/testset_Vid4_gate_development.tar.gz') as archive:
        members={m.name:m for m in archive.getmembers()}
        def decode(name):return cv2.cvtColor(cv2.imdecode(np.frombuffer(archive.extractfile(members[name]).read(),np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB).astype(np.float32)/255
        for scene in ['calendar','foliage','walk']:
            names=sorted(n for n in members if n.startswith('Vid4/BIx4/'+scene+'/') and n.endswith('.png'))
            for start in [0,14,28]:
                if start+7>len(names):continue
                low=[];high=[]
                for name in names[start:start+7]:
                    l=decode(name);g=decode(name.replace('/BIx4/','/GT/'))
                    y,x=(l.shape[0]-64)//2,(l.shape[1]-112)//2
                    low.append(l[y:y+64,x:x+112]);high.append(g[y*4:(y+64)*4,x*4:(x+112)*4])
                yield scene,'train',start,np.stack(low),np.stack(high)
    files=sorted(Path('data/night_flight-640-jpg').rglob('*.jpg'))
    if not files:
        raise ValueError('Existing Night Flight extraction not found')
    for start in [0,70,140]:
        gt=np.stack([cv2.cvtColor(cv2.resize(cv2.imread(str(p)),(448,336),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB).astype(np.float32)/255 for p in files[start:start+7]])
        lr=np.stack([cv2.resize(g,(112,84),interpolation=cv2.INTER_CUBIC) for g in gt])
        yield 'night_flight','train',start,lr,gt


def targets_for_pair(evaluator,s,g,previous_s,previous_g,gt,previous_gt):
    spatial=np.stack([evaluator.pairwise(s+w*(g-s),gt) for w in CANDIDATES],axis=1)
    gt_change=evaluator.pairwise(gt,previous_gt)
    base_time=np.abs(evaluator.pairwise(s,previous_s)-gt_change)
    spatial_gain=(spatial[:,0,None]-spatial)/(spatial[:,0,None]+.03)
    labels=[]
    for u in [0,.5,1]:
        prev=previous_s+u*(previous_g-previous_s)
        temporal=np.stack([np.abs(evaluator.pairwise(s+w*(g-s),prev)-gt_change) for w in CANDIDATES],axis=1)
        temporal_gain=(base_time[:,None]-temporal)/(base_time[:,None]+.01)
        labels.append(np.stack([spatial_gain,temporal_gain],axis=1).astype(np.float32))
    return labels


def make_data(device):
    pp=load_basicvsr_pp('checkpoints/basicvsr_plusplus_reds4.pth',device)
    gan=load_realesrgan('checkpoints/RealESRGAN_x4plus.pth',device)
    evaluator=LPIPSEvaluator(device);rng=np.random.default_rng(20261209)
    examples={'train':[],'validation':[]};labels={'train':[],'validation':[]};records=[]
    for scene,split,start,clean,gt in clips():
        for condition in ['clean','stress']:
            lr=clean if condition=='clean' else stress(clean,rng)
            stable=infer_basicvsr_pp(pp,lr,device);generated=infer_realesrgan(gan,lr,device,use_amp=False)
            h,w=gt.shape[1:3];up=np.stack([cv2.resize(f,(w,h)) for f in lr])
            for current in [1,3,5]:
                positions=[(int(rng.integers(4,h-68)),int(rng.integers(4,w-68))) for _ in range(12)]
                patches=lambda seq,i:np.stack([seq[i,y:y+64,x:x+64] for y,x in positions])
                s,g,s0,g0,t,t0=[patches(seq,i) for seq,i in [(stable,current),(generated,current),(stable,current-1),(generated,current-1),(gt,current),(gt,current-1)]]
                targets=targets_for_pair(evaluator,s,g,s0,g0,t,t0)
                for j,u in enumerate([0,.5,1]):
                    for k,(y,x) in enumerate(positions):
                        cut=lambda seq,i:seq[i,y:y+64,x:x+64]
                        encoded=encode_patch(cut(up,current),cut(up,current-1),s[k],g[k],s0[k],g0[k],np.full((64,64),u,np.float32))
                        examples[split].append(encoded);labels[split].append(targets[j][k])
            records.append({'scene':scene,'split':split,'start':start,'condition':condition,'frames':7})
            print('samples',scene,start,condition,len(examples[split]),flush=True)
    np.savez_compressed(ROOT/'samples.npz',**{split+'_x':np.stack(examples[split]) for split in examples},**{split+'_y':np.stack(labels[split]) for split in labels})
    (ROOT/'samples_protocol.json').write_text(json.dumps(records,indent=2))


def validation(model,x,y):
    with torch.inference_mode():
        pred=torch.cat([model(x[i:i+128]) for i in range(0,len(x),128)]).cpu().numpy()
    idx,_=select_weights(pred);truth=y.cpu().numpy();selected=truth[np.arange(len(idx)),:,idx]
    use=idx>0
    return {'mean_balanced_gain':float(selected.min(axis=1).mean()),
            'selected_fraction':float(use.mean()),
            'both_improve_fraction_selected':float((selected[use].min(axis=1)>0).mean()) if use.any() else 0,
            'mean_spatial_gain':float(selected[:,0].mean()),'mean_temporal_gain':float(selected[:,1].mean())}


def main():
    ROOT.mkdir(exist_ok=True);torch.manual_seed(20261209);torch.set_num_threads(4);cv2.setNumThreads(2)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    protocol={'train_scenes':['coastguard','mobile','calendar','foliage','walk','night_flight'],
        'validation_scenes':['foreman'],'reserved_check_scenes':['container'],
        'excluded_from_training':['REDS4','Vimeo test archive','wild','Vid4 city'],
        'targets':['relative LPIPS reduction','relative temporal LPIPS error reduction'],
        'temporal_target':'abs(LPIPS(current_candidate,previous_fused)-LPIPS(current_GT,previous_GT)); baseline PP on both frames',
        'previous_weights':[0,.5,1],'candidate_weights':CANDIDATES.tolist(),
        'inference_rule':'choose largest predicted minimum of two gains, only if both exceed .02; otherwise w=0',
        'expert_weights_frozen':True,'semantic_whitelist':False,'weight_smoothing':False,
        'loss':'SmoothL1 on two metric-derived gain predictions; no pixel reconstruction error targets',
        'margin':.02,'seed':20261209,'steps':1200,'lr':.001,
        'limits':'small video scene count; sampled patches correlated; fixed-location temporal patches; no guarantee of simultaneous improvement'}
    (ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    if not (ROOT/'samples.npz').exists():make_data(device)
    data=np.load(ROOT/'samples.npz')
    x=torch.from_numpy(data['train_x']).to(device).float()/255;y=torch.from_numpy(data['train_y']).to(device)
    vx=torch.from_numpy(data['validation_x']).to(device).float()/255;vy=torch.from_numpy(data['validation_y']).to(device)
    assert len(x)>1000 and len(vx)>100
    model=PerceptualRouter().to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    best=-float('inf');history=[];state=None
    for step in range(1200):
        model.train();idx=torch.randint(len(x),(96,),device=device)
        loss=F.smooth_l1_loss(model(x[idx]),y[idx],beta=.1)
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
        if (step+1)%100==0:
            model.eval();scores=validation(model,vx,vy)
            history.append({'step':step+1,'train_loss':float(loss),**scores});print(history[-1],flush=True)
            if scores['mean_balanced_gain']>best:
                best=scores['mean_balanced_gain'];state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    assert state is not None
    checkpoint=Path('checkpoints/perceptual_router_v1.pt')
    torch.save({'state_dict':state,'protocol':protocol},checkpoint)
    (ROOT/'training.json').write_text(json.dumps({'train_samples':len(x),'validation_samples':len(vx),
        'checkpoint_sha256':hashlib.file_digest(checkpoint.open('rb'),'sha256').hexdigest(),
        'history':history,'best_validation_balanced_gain':best,'validation_is_not_test':True},indent=2))
    print('training complete',flush=True)


if __name__=='__main__':main()

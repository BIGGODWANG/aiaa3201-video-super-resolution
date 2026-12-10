"""Fixed v2: high-weight supervised loss, detail matching, explicit temporal feature fusion."""
import os
os.environ.setdefault('USE_TF','0');os.environ.setdefault('MPLCONFIGDIR','tmp/matplotlib')
import argparse,json
from pathlib import Path
import numpy as np,torch,cv2
from vsr_project.direct_weight_router import reference_weights
from vsr_project.focused_weight_router import make_router,focused_loss,predict_focused
from train_direct_weights import CACHE,NAMES,error_stats,weight_panel,evaluate
from train_dense_reds import read_sample,write_json,sha

OUT=Path('results/focused_weight_reds_v2')


def step(model,opt,sample,target,device):
    model.train();x=torch.as_tensor(sample['inputs'],device=device);y=torch.as_tensor(target,device=device)
    pred=model(x)[:,0].mean(0);loss=focused_loss(pred,y)
    opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
    return float(loss.detach())


def stats(model,sample,axis,device):
    model.eval();pred=predict_focused(model,sample['inputs'],device,quantize=False)
    target=reference_weights(sample['scores'],axis)
    value=float(focused_loss(torch.from_numpy(pred),torch.from_numpy(target)))
    result=error_stats(pred,target)
    p=pred[4:-4,4:-4];y=target[4:-4,4:-4];high=y>=.7;low=y<=.1
    result.update(objective=value,high_mae=float(np.abs(p[high]-y[high]).mean()) if high.any() else None,
        high_recall=float((p[high]>=.5).mean()) if high.any() else None,
        low_false_high=float((p[low]>=.5).mean()) if low.any() else None)
    return pred,result


def pilot(device,max_steps):
    sample=read_sample(CACHE/'train_001_0.npz');records={};maps={}
    for axis,name in enumerate(NAMES):
        torch.manual_seed(20261228+axis);model=make_router(name).to(device)
        opt=torch.optim.Adam(model.parameters(),lr=.001);target=reference_weights(sample['scores'],axis)
        baseline=error_stats(np.full_like(target,.5),target)['mae'];passed=False;history=[]
        for k in range(1,max_steps+1):
            loss=step(model,opt,sample,target,device)
            if k%100==0 or k==max_steps:
                pred,result=stats(model,sample,axis,device)
                passed=result['mae']<(.10 if axis==0 else .16) and result['mae']<baseline*.55 and result['phase_bias_range']<.025
                history.append({'step':k,'loss':loss,**result,'passes':passed})
                print('pilot',name,k,result,'pass',passed,flush=True)
                if passed:break
        maps[name]=pred;records[name]={'passes':passed,'history':history}
        write_json(OUT/'pilot.json',records)
        torch.save({'state_dict':model.state_dict(),'purpose':'single training crop only, not final'},OUT/f'pilot_{name}.pt')
    weight_panel(sample,maps,OUT/'pilot_001_weights.png','高权重/细节监督小样本诊断｜REDS001｜连续预测，非泛化')
    assert all(r['passes'] for r in records.values()),'Pilot failed; do not expand training'


def train(device,steps,protocol):
    files=sorted(CACHE.glob('train_*.npz'));validation=[read_sample(p) for p in sorted(CACHE.glob('validation_*.npz'))]
    assert len(files)==72 and len(validation)==6
    records={}
    for axis,name in enumerate(NAMES):
        checkpoint=Path('checkpoints')/f'focused_weight_reds_{name}_v2.pt'
        if checkpoint.exists():raise FileExistsError(checkpoint)
        torch.manual_seed(20261229+axis);rng=np.random.default_rng(20261229+axis)
        model=make_router(name).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00002)
        order=[];best=float('inf');history=[]
        for k in range(1,steps+1):
            if not order:order=list(rng.permutation(len(files)))
            sample=read_sample(files[order.pop()]);loss=step(model,opt,sample,reference_weights(sample['scores'],axis),device);scheduler.step()
            if k%100==0:print('train',name,k,loss,flush=True)
            if k%400==0 or k==steps:
                values=[stats(model,s,axis,device)[1] for s in validation]
                score=float(np.mean([r['objective'] for r in values]))
                history.append({'step':k,'loss':loss,'validation_objective':score,'per_scene':values})
                if score<best:
                    best=score;torch.save({'state_dict':model.state_dict(),'metric':name,'selected_step':k,'protocol':protocol},checkpoint)
                records[name]={'history':history,'best_validation_objective':best,'checkpoint_sha256':sha(checkpoint)}
                write_json(OUT/'training.json',records);print('validation',name,k,score,flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['all','pilot','train','evaluate'],default='all')
    parser.add_argument('--steps',type=int,default=1600);parser.add_argument('--pilot-steps',type=int,default=1000);args=parser.parse_args()
    torch.set_num_threads(4);cv2.setNumThreads(2);device=torch.device('cuda');OUT.mkdir(exist_ok=True)
    source=json.loads(Path('results/direct_weight_reds_v1/protocol.json').read_text())
    protocol={'train':source['train'],'validation':source['validation'],'excluded_evaluation':source['excluded_evaluation'],
        'source_protocol_sha256':sha('results/direct_weight_reds_v1/protocol.json'),'cache_sha256':source['cache_sha256'],
        'expert_sha256':source['expert_sha256'],'steps':args.steps,'pilot_steps':args.pilot_steps,
        'labels':'same cached float32 candidate argmin, 0:.1:1, direct weight supervision; no new oracle claims',
        'loss':'normalized (1+2*reference_weight)*SmoothL1(beta=.05) + .25*mean gradient error at scales1/2/4; HR border4 excluded',
        'spatial_architecture':'same small 2D U-Net as direct v1, changed supervision only',
        'temporal_architecture':'30 channels: previous18 plus signed LR/PP/GAN differences and absolute disagreement of expert differences; 2D encoders, two 3D temporal convolutions, learned temporal feature pooling, shared spatial decoder',
        'temporal_limits':'no optical-flow alignment; one fixed-image-coordinate map per seven-frame clip remains, consistent with cached labels',
        'selection':'own weighted reference objective on six validation crops; each400 steps; no PSNR/SSIM loss',
        'combination':'each map quantized .1, then arithmetic mean; no post weight enhancement by default',
        'standard_only':True,'pilot_weights_not_transferred':True,
        'limitations':'multi-change exploratory version, not a causal ablation; validation already inspected and reused, no new blind claim'}
    p=OUT/'protocol.json'
    if p.exists():assert json.loads(p.read_text())==protocol
    else:write_json(p,protocol)
    if args.stage in ['all','pilot']:pilot(device,args.pilot_steps)
    if args.stage in ['all','train']:
        assert all(r['passes'] for r in json.loads((OUT/'pilot.json').read_text()).values())
        train(device,args.steps,protocol)
    if args.stage in ['all','evaluate']:
        evaluate(device,root=OUT,checkpoint_pattern='focused_weight_reds_{name}_v2.pt',factory=make_router,predictor=predict_focused)


if __name__=='__main__':main()

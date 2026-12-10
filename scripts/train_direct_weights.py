"""Directly fit GT candidate-optimal weight maps; pilot must pass before full training."""
import os
os.environ.setdefault('USE_TF','0')
os.environ.setdefault('MPLCONFIGDIR','tmp/matplotlib')
import argparse,csv,json
from pathlib import Path
import numpy as np,torch,cv2
from torch.nn import functional as F
from vsr_project.direct_weight_router import DirectWeightRouter,reference_weights,predict_direct
from train_dense_reds import read_sample,sha,write_json,metric_values,plot,METHODS
from vsr_project.perceptual_metrics import LPIPSEvaluator
from vsr_project.metrics import evaluate_sequence

OUT=Path('results/direct_weight_reds_v1')
CACHE=Path('results/dense_reds_v1/cache')
NAMES=['lpips','temporal']


def error_stats(pred,target):
    e=(pred-target)[4:-4,4:-4]
    phases=np.array([[e[i::4,j::4].mean() for j in range(4)] for i in range(4)])
    return {'mae':float(np.abs(e).mean()),'phase_bias_range':float(np.ptp(phases))}


def fit_step(model,optimizer,sample,target,device):
    model.train()
    x=torch.as_tensor(sample['inputs'],device=device)
    y=torch.as_tensor(target,device=device)
    output=model(x)[:,0].mean(0)
    loss=F.smooth_l1_loss(output[4:-4,4:-4],y[4:-4,4:-4],beta=.05)
    optimizer.zero_grad();loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step()
    return float(loss.detach())


def weight_panel(sample,maps,path,title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.unicode_minus':False})
    fig,axes=plt.subplots(2,3,figsize=(11,8))
    targets=[reference_weights(sample['scores'],i) for i in [0,1]]
    for ax,im,label in zip(axes.flat,[*targets,(targets[0]+targets[1])/2,maps['lpips'],maps['temporal'],(maps['lpips']+maps['temporal'])/2],
        ['LPIPS参考权重','时间参考权重','参考均值（非共同最优）','直接监督：LPIPS预测','直接监督：时间预测','预测权重均值']):
        drawn=ax.imshow(im,cmap='Blues',vmin=0,vmax=1,interpolation='nearest');ax.set_title(label);ax.axis('off')
    fig.colorbar(drawn,ax=list(axes.flat),fraction=.025)
    fig.suptitle(title+'\n统一色标0–1；参考候选0:0.1:1；片段内固定位置；GT不输入网络')
    fig.savefig(path,dpi=150);plt.close(fig)


def pilot(device,max_steps):
    sample=read_sample(CACHE/'train_001_0.npz');results={};maps={}
    for axis,name in enumerate(NAMES):
        torch.manual_seed(20261226+axis)
        target=reference_weights(sample['scores'],axis)
        model=DirectWeightRouter().to(device)
        optimizer=torch.optim.Adam(model.parameters(),lr=.001)
        baseline=error_stats(np.full_like(target,.5),target)['mae']
        history=[];passed=False
        for step in range(1,max_steps+1):
            loss=fit_step(model,optimizer,sample,target,device)
            if step%100==0 or step==max_steps:
                model.eval();pred=predict_direct(model,sample['inputs'],device,quantize=False)
                stats=error_stats(pred,target)
                passed=stats['mae']<(.10 if axis==0 else .16) and stats['mae']<baseline*.55 and stats['phase_bias_range']<.025
                history.append({'step':step,'loss':loss,**stats,'passes':passed})
                print('pilot',name,step,stats,'pass',passed,flush=True)
                if passed:break
        maps[name]=pred
        torch.save({'state_dict':model.state_dict(),'purpose':'single training sample fit diagnostic, not final model'},OUT/f'pilot_{name}.pt')
        results[name]={'passes':passed,'constant_half_mae':baseline,'history':history}
        write_json(OUT/'pilot.json',results)
    weight_panel(sample,maps,OUT/'pilot_001_weights.png','单训练样本拟合检查｜REDS001 第11–17帧｜非泛化结果')
    if not all(result['passes'] for result in results.values()):
        raise RuntimeError('Pilot fit did not pass; full training intentionally not started')


def train(device,steps,protocol):
    paths=sorted(CACHE.glob('train_*.npz'));assert len(paths)==72
    validation=[read_sample(p) for p in sorted(CACHE.glob('validation_*.npz'))];assert len(validation)==6
    records={}
    for axis,name in enumerate(NAMES):
        checkpoint=Path('checkpoints')/f'direct_weight_reds_{name}_v1.pt'
        if checkpoint.exists():raise FileExistsError(checkpoint)
        torch.manual_seed(20261227+axis);rng=np.random.default_rng(20261227+axis)
        model=DirectWeightRouter().to(device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.00002)
        order=[];history=[];best=float('inf')
        for step in range(1,steps+1):
            if not order:order=list(rng.permutation(len(paths)))
            sample=read_sample(paths[order.pop()])
            loss=fit_step(model,optimizer,sample,reference_weights(sample['scores'],axis),device)
            scheduler.step()
            if step%100==0:print('train',name,step,'weight_loss',loss,flush=True)
            if step%400==0 or step==steps:
                model.eval();maes=[];phase=[]
                for sample in validation:
                    pred=predict_direct(model,sample['inputs'],device,quantize=False)
                    stats=error_stats(pred,reference_weights(sample['scores'],axis))
                    maes.append(stats['mae']);phase.append(stats['phase_bias_range'])
                score=float(np.mean(maes));history.append({'step':step,'loss':loss,'validation_weight_mae':score,'max_phase_bias':float(max(phase))})
                if score<best:
                    best=score
                    torch.save({'state_dict':model.state_dict(),'metric':name,'selected_step':step,'protocol':protocol},checkpoint)
                records[name]={'history':history,'best_validation_weight_mae':best,'checkpoint_sha256':sha(checkpoint)}
                write_json(OUT/'training.json',records)
                print('validation weights',name,step,score,flush=True)


def evaluate(device,root=OUT,checkpoint_pattern='direct_weight_reds_{name}_v1.pt',factory=None,predictor=predict_direct):
    models={}
    for name in NAMES:
        model=(factory(name) if factory is not None else DirectWeightRouter()).to(device)
        payload=torch.load(Path('checkpoints')/checkpoint_pattern.format(name=name),map_location=device,weights_only=False)
        model.load_state_dict(payload['state_dict']);model.eval();models[name]=model
    evaluator=LPIPSEvaluator(device);rows=[];weight_rows=[]
    # Include two fixed training examples to make training-vs-validation fit visible.
    for split in ['train','validation']:
        paths=([CACHE/'train_001_0.npz',CACHE/'train_009_0.npz'] if split=='train' else sorted(CACHE.glob('validation_*.npz')))
        folder=root/split;folder.mkdir(exist_ok=True)
        for path in paths:
            sample=read_sample(path);scene=str(sample['scene']);h,w=sample['gt'].shape[1:3]
            maps={name:predictor(model,sample['inputs'],device) for name,model in models.items()}
            maps['average']=(maps['lpips']+maps['temporal'])/2
            maps.update(basicvsr_pp=np.zeros((h,w),np.float32),uniform50=np.full((h,w),.5,np.float32),realesrgan=np.ones((h,w),np.float32))
            current=[]
            for method in METHODS:
                pred=sample['stable']+maps[method][None,...,None]*(sample['generated']-sample['stable'])
                values=evaluate_sequence(pred,sample['gt'],crop=4);values.update(metric_values(pred,sample['gt'],evaluator,device))
                row={'scene':scene,'split':split,'start':int(sample['start']),'method':method,
                    **{k:values[k] for k in ['psnr','ssim','lpips','tlpips_error']}}
                rows.append(row);current.append(row)
            for axis,name in enumerate(NAMES):
                weight_rows.append({'scene':scene,'split':split,'metric':name,
                    **error_stats(maps[name],reference_weights(sample['scores'],axis)),
                    'pred_mean':float(maps[name].mean()),'target_mean':float(reference_weights(sample['scores'],axis).mean())})
            np.savez_compressed(folder/f'{scene}_weights.npz',**maps,scores=sample['scores'])
            plot(sample,current,maps,folder=folder,validation=True)
            if split=='train':
                # Replace validation wording when displaying training crops.
                weight_panel(sample,maps,folder/f'{scene}_fit.png',f'训练样本拟合｜REDS {scene}｜非泛化结果')
            print('six-way',split,scene,flush=True)
    for name,records in [('metrics',rows),('weight_fit',weight_rows)]:
        with (root/f'{name}.csv').open('w',newline='',encoding='utf-8-sig') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    aggregate={method:{key:float(np.mean([r[key] for r in rows if r['split']=='validation' and r['method']==method]))
        for key in ['psnr','ssim','lpips','tlpips_error']} for method in METHODS}
    write_json(root/'validation_summary.json',{'scope':'six validation-video crops, seven frames each; used to select checkpoints, not independent test',
        'metrics':aggregate,'average_beats_PP_and_uniform_both':all(aggregate['average'][key]<aggregate[b][key]
            for key in ['lpips','tlpips_error'] for b in ['basicvsr_pp','uniform50'])})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['pilot','train','evaluate','all'],default='all')
    parser.add_argument('--steps',type=int,default=1600);parser.add_argument('--pilot-steps',type=int,default=1000);args=parser.parse_args()
    torch.set_num_threads(4);cv2.setNumThreads(2);device=torch.device('cuda')
    OUT.mkdir(exist_ok=True)
    source=json.loads(Path('results/dense_reds_v1/protocol.json').read_text())
    assert not set(source['train'])&set(source['validation'])
    assert not set(source['train']+source['validation'])&set(source['excluded_evaluation'])
    protocol={'train':source['train'],'validation':source['validation'],'excluded_evaluation':source['excluded_evaluation'],
        'source_cache_protocol_sha256':sha('results/dense_reds_v1/protocol.json'),
        'cache_sha256':{p.name:sha(p) for p in sorted(CACHE.glob('*.npz'))},
        'expert_sha256':source['expert_sha256'],'steps':args.steps,'pilot_max_steps':args.pilot_steps,
        'supervision':'each independent network directly regresses its own GT candidate-optimal weight map; SmoothL1 beta .05, HR border 4 excluded',
        'target':'float32 cached spatial-LPIPS/temporal map scores argmin over 0:.1:1; not regressed score/gain',
        'architecture':'two independent small U-Nets; bilinear feature upsampling plus shared stride-one convolutions; no PixelShuffle',
        'selection':'each own validation reference-weight MAE, every 400 steps; no PSNR/SSIM loss',
        'inference':'six pair predictions averaged, rounded to tenths; arithmetic mean of two weights; fixed position map for seven frames',
        'input':'18 channels from LR/current previous experts; GT never an input; no separate probability gate, semantic whitelist or post weight smoothing',
        'standard_only':True,'pilot':'single training crop, no transfer of pilot weights to full training'}
    path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol,'Protect experiment protocol'
    else:write_json(path,protocol)
    if args.stage in ['all','pilot']:pilot(device,args.pilot_steps)
    if args.stage in ['all','train']:
        result=json.loads((OUT/'pilot.json').read_text());assert all(result[n]['passes'] for n in NAMES)
        train(device,args.steps,protocol)
    if args.stage in ['all','evaluate']:evaluate(device)


if __name__=='__main__':main()

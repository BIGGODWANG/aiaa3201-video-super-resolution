"""LPIPS-only continuation: reference separation and four-clip accumulated batches."""
import os
os.environ.setdefault('USE_TF','0');os.environ.setdefault('MPLCONFIGDIR','tmp/matplotlib')
import argparse,csv,json
from pathlib import Path
import cv2,numpy as np,torch
from vsr_project.direct_weight_router import DirectWeightRouter,reference_weights,predict_direct
from pilot_lpips_contrast import contrast_loss,fit_stats
from train_dense_reds import read_sample,write_json,sha,metric_values,plot,METHODS
from vsr_project.perceptual_metrics import LPIPSEvaluator
from vsr_project.metrics import evaluate_sequence

OUT=Path('results/lpips_contrast_reds_v3');CACHE=Path('results/dense_reds_v1/cache')
CHECKPOINT=Path('checkpoints/lpips_contrast_reds_v3.pt')


def validate(model,samples,device):
    model.eval();values=[]
    for sample in samples:
        pred=predict_direct(model,sample['inputs'],device,quantize=False)
        target=reference_weights(sample['scores'],0)
        values.append({'scene':str(sample['scene']),**fit_stats(pred,target),
            'objective':float(contrast_loss(torch.from_numpy(pred),torch.from_numpy(target)))})
    return values


def train(device,steps,protocol,pilot):
    if CHECKPOINT.exists():raise FileExistsError('Protect selected model')
    model=DirectWeightRouter().to(device);model.load_state_dict(torch.load(pilot,map_location=device,weights_only=False)['state_dict'])
    opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00002)
    files=sorted(CACHE.glob('train_*.npz'));validation=[read_sample(p) for p in sorted(CACHE.glob('validation_*.npz'))]
    assert len(files)==72 and len(validation)==6
    rng=np.random.default_rng(20261231);order=[];history=[];best=float('inf')
    (OUT/'checkpoints').mkdir(exist_ok=True)
    for k in range(1,steps+1):
        model.train();opt.zero_grad();losses=[]
        for _ in range(4):
            if not order:order=list(rng.permutation(len(files)))
            s=read_sample(files[order.pop()]);x=torch.as_tensor(s['inputs'],device=device)
            target=torch.as_tensor(reference_weights(s['scores'],0),device=device)
            pred=model(x)[:,0].mean(0);loss=contrast_loss(pred,target)/4
            loss.backward();losses.append(float(loss.detach())*4)
        torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();scheduler.step()
        if k%50==0:print('LPIPS contrast',k,'loss',float(np.mean(losses)),flush=True)
        if k%100==0 or k==steps:
            values=validate(model,validation,device);score=float(np.mean([r['objective'] for r in values]))
            history.append({'step':k,'train_batch_loss':float(np.mean(losses)),'validation_objective':score,'per_scene':values})
            payload={'state_dict':model.state_dict(),'step':k,'selected_step':k,'protocol':protocol}
            torch.save(payload,OUT/'checkpoints'/f'step{k}.pt')
            if score<best:best=score;torch.save(payload,CHECKPOINT)
            torch.save({**payload,'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),'order':order,'rng':rng.bit_generator.state},OUT/'last.pt')
            write_json(OUT/'training.json',{'history':history,'best_validation_objective':best,'checkpoint_sha256':sha(CHECKPOINT)})
            print('LPIPS contrast validation',k,score,values,flush=True)


def evaluate(device,root=OUT,checkpoint=CHECKPOINT,experiment_label=None):
    payload=torch.load(checkpoint,map_location=device,weights_only=False);model=DirectWeightRouter().to(device)
    model.load_state_dict(payload['state_dict']);model.eval();evaluator=LPIPSEvaluator(device);rows=[];fits=[]
    for split in ['train','validation']:
        folder=root/split;folder.mkdir(exist_ok=True)
        files=([CACHE/f for f in ['train_001_0.npz','train_009_0.npz','train_019_0.npz','train_174_1.npz']]
            if split=='train' else sorted(CACHE.glob('validation_*.npz')))
        for f in files:
            sample=read_sample(f);scene=str(sample['scene']);crop=f.stem.split('_')[-1]
            w=predict_direct(model,sample['inputs'],device)
            # Temporal network is paused. Reuse exactly the old direct-v1 map,
            # do not select/train another temporal network for this experiment.
            if split=='validation':
                with np.load(Path('results/direct_weight_reds_v1/validation')/f'{scene}_weights.npz') as d:temp=d['temporal']
            elif (Path('results/direct_weight_reds_v1/train')/f'{scene}_weights.npz').exists() and crop=='0':
                with np.load(Path('results/direct_weight_reds_v1/train')/f'{scene}_weights.npz') as d:temp=d['temporal']
            else:
                # No prior temporal artifact exists for these pilot-only crops;
                # save LPIPS fit only, do not invent a sixth baseline.
                fits.append({'scene':scene,'crop':crop,'split':split,**fit_stats(w,reference_weights(sample['scores'],0))})
                np.savez_compressed(folder/f'{scene}_crop{crop}_lpips_only.npz',lpips=w,target=reference_weights(sample['scores'],0))
                continue
            maps={'lpips':w,'temporal':temp,'average':(w+temp)/2,
                'basicvsr_pp':np.zeros_like(w),'uniform50':np.full_like(w,.5),'realesrgan':np.ones_like(w)}
            current=[]
            for method in METHODS:
                pred=sample['stable']+maps[method][None,...,None]*(sample['generated']-sample['stable'])
                v=evaluate_sequence(pred,sample['gt'],crop=4);v.update(metric_values(pred,sample['gt'],evaluator,device))
                r={'scene':scene,'split':split,'start':int(sample['start']),'method':method,'temporal_control':'direct_v1_frozen',**{key:v[key] for key in ['psnr','ssim','lpips','tlpips_error']}}
                if experiment_label is not None:r['experiment_label']=experiment_label
                rows.append(r);current.append(r)
            fits.append({'scene':scene,'crop':crop,'split':split,**fit_stats(w,reference_weights(sample['scores'],0))})
            np.savez_compressed(folder/f'{scene}_weights.npz',**maps,scores=sample['scores'])
            plot(sample,current,maps,folder=folder,validation=True)
            print('LPIPS-only update six-way',split,scene,flush=True)
    for filename,data in [('metrics',rows),('weight_fit',fits)]:
        with (root/f'{filename}.csv').open('w',newline='',encoding='utf-8-sig') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    aggregate={m:{k:float(np.mean([r[k] for r in rows if r['split']=='validation' and r['method']==m]))
        for k in ['psnr','ssim','lpips','tlpips_error']} for m in METHODS}
    write_json(root/'validation_summary.json',{'metrics':aggregate,'scope':'six previously inspected validation crops, not independent test',
        'temporal':'direct v1 frozen map reused as existing control, not updated',
        'selected_step':payload['step'],'lpips_beats_PP_and_uniform':all(aggregate['lpips']['lpips']<aggregate[b]['lpips'] for b in ['basicvsr_pp','uniform50'])})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--steps',type=int,default=800);parser.add_argument('--stage',choices=['all','train','evaluate'],default='all');args=parser.parse_args()
    torch.set_num_threads(4);cv2.setNumThreads(2);device=torch.device('cuda');OUT.mkdir(exist_ok=True)
    pilot_root=Path('results/lpips_contrast_pilot_v3');result=json.loads((pilot_root/'summary.json').read_text());assert result['passes']
    pilot=pilot_root/f'lpips_step{result["last_step"]}.pt'
    source=json.loads(Path('results/direct_weight_reds_v1/protocol.json').read_text())
    protocol={'train':source['train'],'validation':source['validation'],'excluded_evaluation':source['excluded_evaluation'],
        'source_cache_sha256':source['cache_sha256'],'expert_sha256':source['expert_sha256'],'pilot_sha256':sha(pilot),
        'initialization':'four training crops, contrast pilot300 accumulated updates; all within train split, not transferred from validation/test',
        'steps':args.steps,'batch_clips':4,'input':'six adjacent-pair inputs per clip,18 channels, no GT input',
        'architecture':'unchanged DirectWeightRouter, no added width/depth',
        'loss':'focused reference loss plus .5*relu(.5-(mean prediction on reference>=.7 minus mean on reference<=.1))',
        'selection':'own reference contrast objective averaged on six validation crops, every100 updates; all checkpoint weights and final optimizer state retained',
        'temporal':'paused, existing direct v1 control reused for six-way display only','standard_only':True,
        'limits':'pilot pretraining plus3200 clip exposures changes training budget; cannot attribute effects to loss alone; validation already inspected'}
    p=OUT/'protocol.json'
    if p.exists():assert json.loads(p.read_text())==protocol
    else:write_json(p,protocol)
    if args.stage in ['all','train']:train(device,args.steps,protocol,pilot)
    if args.stage in ['all','evaluate']:evaluate(device)


if __name__=='__main__':main()

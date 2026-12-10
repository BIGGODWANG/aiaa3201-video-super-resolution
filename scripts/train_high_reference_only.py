"""Single-factor LPIPS experiment against original direct-v1 settings."""
import os
os.environ.setdefault('USE_TF','0');os.environ.setdefault('MPLCONFIGDIR','tmp/matplotlib')
import json,argparse,hashlib
from pathlib import Path
import cv2,numpy as np,torch
from vsr_project.direct_weight_router import DirectWeightRouter,reference_weights,predict_direct
from vsr_project.high_reference_loss import high_reference_loss
from train_dense_reds import read_sample,sha,write_json
from train_direct_weights import error_stats
from train_lpips_contrast import evaluate

OUT=Path('results/lpips_high_reference_only');CACHE=Path('results/dense_reds_v1/cache')
CHECKPOINT=Path('checkpoints/lpips_high_reference_only.pt')


def train(device,protocol):
    if CHECKPOINT.exists():raise FileExistsError('Preserve selected checkpoint')
    files=sorted(CACHE.glob('train_*.npz'));validation=[read_sample(p) for p in sorted(CACHE.glob('validation_*.npz'))]
    assert len(files)==72 and len(validation)==6
    # Exact original direct-v1 LPIPS seeds, architecture, update order and schedule.
    torch.manual_seed(20261227);rng=np.random.default_rng(20261227)
    model=DirectWeightRouter().to(device)
    initial_hash=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
    write_json(OUT/'initialization.json',{'seed':20261227,'initial_state_sha256':initial_hash})
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,1600,eta_min=.00002)
    order=[];trace=[];history=[];best=float('inf');(OUT/'checkpoints').mkdir(exist_ok=True)
    for step in range(1,1601):
        if not order:order=list(rng.permutation(len(files)))
        path=files[order.pop()];trace.append(path.name);sample=read_sample(path)
        x=torch.as_tensor(sample['inputs'],device=device);target=torch.as_tensor(reference_weights(sample['scores'],0),device=device)
        model.train();output=model(x)[:,0].mean(0)
        loss=high_reference_loss(output,target)
        optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step();scheduler.step()
        if step%100==0:print('High-reference-only',step,float(loss.detach()),flush=True)
        if step%400==0:
            model.eval();records=[]
            for s in validation:
                pred=predict_direct(model,s['inputs'],device,quantize=False);y=reference_weights(s['scores'],0)
                records.append({'scene':str(s['scene']),**error_stats(pred,y)})
            # Unchanged original selection metric, not a new weighted criterion.
            score=float(np.mean([r['mae'] for r in records]));history.append({'step':step,'train_loss':float(loss.detach()),'validation_weight_mae':score,'per_scene':records})
            payload={'state_dict':model.state_dict(),'step':step,'selected_step':step,'protocol':protocol}
            torch.save(payload,OUT/'checkpoints'/f'step{step}.pt')
            if score<best:best=score;torch.save(payload,CHECKPOINT)
            torch.save({**payload,'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'order':order,'rng':rng.bit_generator.state},OUT/'last.pt')
            write_json(OUT/'training.json',{'history':history,'best_validation_weight_mae':best,'checkpoint_sha256':sha(CHECKPOINT)})
            write_json(OUT/'sample_order.json',trace)
            print('High-reference-only validation',step,score,flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['all','train','evaluate'],default='all');args=parser.parse_args()
    torch.set_num_threads(4);cv2.setNumThreads(2);device=torch.device('cuda');OUT.mkdir(exist_ok=True)
    source=json.loads(Path('results/direct_weight_reds_v1/protocol.json').read_text())
    protocol={'train':source['train'],'validation':source['validation'],'excluded_evaluation':source['excluded_evaluation'],
        'source_cache_sha256':source['cache_sha256'],'expert_sha256':source['expert_sha256'],
        'baseline_protocol_sha256':sha('results/direct_weight_reds_v1/protocol.json'),
        'single_change':'SmoothL1(beta .05) per pixel becomes normalized (1+2*GT_reference_weight)*SmoothL1; no other training change',
        'unchanged':{'architecture':'DirectWeightRouter','seed':20261227,'sampling_seed':20261227,'initialization':'fresh random, no pilot transfer',
            'optimizer':'AdamW','lr':.001,'weight_decay':.0001,'scheduler':'CosineAnnealingLR','eta_min':.00002,
            'steps':1600,'batch_clips':1,'pairs_per_clip':6,'gradient_clip':5,'border_crop':4,
            'validation_every':400,'selection':'unweighted reference-weight MAE','quantization':.1,
            'input':'18 channels, average six pair predictions, no GT input'},
        'excluded_changes':['no gradient/detail loss','no contrast/separation loss','no architecture change','no larger batch','no learning-rate change','no four-sample warmstart','no output gain/gamma'],
        'temporal':'paused; frozen direct-v1 maps reused only as comparison control','standard_only':True,
        'limits':'same-seed single-factor comparison to historical baseline, not multiple-seed statistical proof; validation previously inspected'}
    path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol
    else:write_json(path,protocol)
    if args.stage in ['all','train']:train(device,protocol)
    if args.stage in ['all','evaluate']:
        evaluate(device,root=OUT,checkpoint=CHECKPOINT,experiment_label='high_reference_only')


if __name__=='__main__':main()

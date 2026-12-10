"""Frozen dense REDS routers: four course videos, standard inputs, 14--20 only."""
import os
os.environ.setdefault('USE_TF','0')
os.environ.setdefault('MPLCONFIGDIR','tmp/matplotlib')
import csv,json
import argparse
from pathlib import Path
import cv2,lpips,numpy as np,torch
from train_dense_reds import OUT,METHODS,sha,write_json,local_maps,metric_values,plot
from vsr_project.dense_routers import DenseMetricRouter,WEIGHTS,encode_pairs,predict_weights
from vsr_project.basicvsr_pp import load_basicvsr_pp,infer_basicvsr_pp
from vsr_project.realesrgan import load_realesrgan,infer_realesrgan
from vsr_project.perceptual_metrics import LPIPSEvaluator
from vsr_project.metrics import evaluate_sequence
from vsr_project.io import read_rgb


def main():
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group()
    group.add_argument('--direct',action='store_true');group.add_argument('--focused',action='store_true');args=parser.parse_args()
    root=Path('results/focused_weight_reds_v2') if args.focused else (Path('results/direct_weight_reds_v1') if args.direct else OUT)
    if args.focused:
        from vsr_project.focused_weight_router import make_router,predict_focused as predictor
    elif args.direct:
        from vsr_project.direct_weight_router import DirectWeightRouter as Router,predict_direct as predictor
    else:Router,predictor=DenseMetricRouter,predict_weights
    checkpoint_prefix='focused_weight_reds' if args.focused else ('direct_weight_reds' if args.direct else 'dense_reds')
    version='v2' if args.focused else 'v1'
    folder=root/'reds4_check28';folder.mkdir(exist_ok=True)
    if (folder/'summary.json').exists():raise FileExistsError('Frozen check already completed; preserve results')
    torch.set_num_threads(4);cv2.setNumThreads(2);device=torch.device('cuda')
    training=json.loads((root/'training.json').read_text());models={};hashes={}
    for name in ['lpips','temporal']:
        path=Path('checkpoints')/f'{checkpoint_prefix}_{name}_{version}.pt';hashes[name]=sha(path)
        assert hashes[name]==training[name]['checkpoint_sha256']
        payload=torch.load(path,map_location=device,weights_only=False)
        assert not set(payload['protocol']['train']+payload['protocol']['validation']) & {'000','011','015','020'}
        model=(make_router(name) if args.focused else Router()).to(device);model.load_state_dict(payload['state_dict']);model.eval();models[name]=model
    write_json(folder/'protocol.json',{'sequences':['000','011','015','020'],'start':14,'end':20,
        'frames':28,'pairs':24,'standard_only':True,'scale':4,'crop':4,'color':'RGB',
        'checkpoint_sha256':hashes,'candidate_weights':WEIGHTS.tolist(),
        'scope':'Router-training-isolated course REDS4, previously inspected in historical experiments. Not a new blind benchmark.',
        'selection':'Frozen before this check; no tuning here; no claim of full REDS4 coverage'})
    pp=load_basicvsr_pp('checkpoints/basicvsr_plusplus_reds4.pth',device)
    gan=load_realesrgan('checkpoints/RealESRGAN_x4plus.pth',device)
    evaluator=LPIPSEvaluator(device)
    local=lpips.LPIPS(net='alex',spatial=True,verbose=False).to(device).eval();rows=[]
    for scene in ['000','011','015','020']:
        names=[f'{i:08d}.png' for i in range(14,21)]
        low=np.stack([read_rgb(Path('data/REDS4/sharp_bicubic')/scene/f) for f in names])
        gt=np.stack([read_rgb(Path('data/REDS4/GT')/scene/f) for f in names])
        s=infer_basicvsr_pp(pp,low,device);g=infer_realesrgan(gan,low,device,use_amp=False)
        h,w=gt.shape[1:3];up=np.stack([cv2.resize(im,(w,h),interpolation=cv2.INTER_CUBIC) for im in low])
        inputs=encode_pairs(up,s,g)
        maps={name:predictor(model,inputs,device) for name,model in models.items()}
        maps['average']=(maps['lpips']+maps['temporal'])/2
        maps.update(basicvsr_pp=np.zeros((h,w),np.float32),uniform50=np.full((h,w),.5,np.float32),realesrgan=np.ones((h,w),np.float32))
        current=[]
        for method in METHODS:
            pred=s+maps[method][None,...,None]*(g-s)
            values=evaluate_sequence(pred,gt,crop=4);values.update(metric_values(pred,gt,evaluator,device))
            row={'scene':scene,'start':14,'method':method,**{k:values[k] for k in ['psnr','ssim','lpips','tlpips_error']}}
            rows.append(row);current.append(row)
        gt_time=local_maps(local,gt[1:],gt[:-1],device);scores=[]
        for weight in WEIGHTS:
            pred=s+weight*(g-s)
            scores.append(np.stack([local_maps(local,pred,gt,device).mean(0),
                np.abs(local_maps(local,pred[1:],pred[:-1],device)-gt_time).mean(0)]))
        scores=np.stack(scores,axis=1)
        np.savez_compressed(folder/f'{scene}_weights.npz',**maps,scores=scores)
        plot({'scene':scene,'start':14,'gt':gt,'scores':scores},current,maps,folder=folder,validation=False)
        with (folder/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        print('REDS4',scene,'completed',flush=True)
    aggregate={method:{k:float(np.mean([r[k] for r in rows if r['method']==method]))
        for k in ['psnr','ssim','lpips','tlpips_error']} for method in METHODS}
    per_scene=[]
    for scene in ['000','011','015','020']:
        group={r['method']:r for r in rows if r['scene']==scene}
        per_scene.append({'scene':scene,'average_beats_PP_both':all(group['average'][k]<group['basicvsr_pp'][k] for k in ['lpips','tlpips_error']),
            'average_beats_uniform_both':all(group['average'][k]<group['uniform50'][k] for k in ['lpips','tlpips_error'])})
    write_json(folder/'summary.json',{'metrics':aggregate,'per_scene':per_scene,
        'average_beats_PP_and_uniform_both':all(aggregate['average'][k]<aggregate[b][k]
            for k in ['lpips','tlpips_error'] for b in ['basicvsr_pp','uniform50']),
        'scope':'28 standard-input frames only, frozen models; no full benchmark or broad generalization guarantee'})
    for name in hashes:assert sha(Path('checkpoints')/f'{checkpoint_prefix}_{name}_{version}.pt')==hashes[name]


if __name__=='__main__':main()

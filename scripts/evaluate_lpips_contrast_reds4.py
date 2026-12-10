"""LPIPS-only frozen update; reuse old temporal control without running that network."""
import os
os.environ.setdefault('USE_TF','0');os.environ.setdefault('MPLCONFIGDIR','tmp/matplotlib')
import csv,json,argparse
from pathlib import Path
import cv2,numpy as np,torch
from train_dense_reds import sha,write_json,metric_values,plot,METHODS
from vsr_project.direct_weight_router import DirectWeightRouter,predict_direct
from vsr_project.dense_routers import encode_pairs
from vsr_project.basicvsr_pp import load_basicvsr_pp,infer_basicvsr_pp
from vsr_project.realesrgan import load_realesrgan,infer_realesrgan
from vsr_project.perceptual_metrics import LPIPSEvaluator
from vsr_project.metrics import evaluate_sequence
from vsr_project.io import read_rgb

ROOT=Path('results/lpips_contrast_reds_v3');OLD=Path('results/direct_weight_reds_v1/reds4_check28')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--high-reference-only',action='store_true');args=parser.parse_args()
    root=Path('results/lpips_high_reference_only') if args.high_reference_only else ROOT
    torch.set_num_threads(4);cv2.setNumThreads(2);device=torch.device('cuda')
    folder=root/'reds4_check28';folder.mkdir(exist_ok=True)
    if (folder/'summary.json').exists():raise FileExistsError('Preserve frozen check')
    checkpoint=Path('checkpoints/lpips_high_reference_only.pt' if args.high_reference_only else 'checkpoints/lpips_contrast_reds_v3.pt');payload=torch.load(checkpoint,map_location=device,weights_only=False)
    protocol=payload['protocol'];assert not set(protocol['train']+protocol['validation'])&{'000','011','015','020'}
    for name,expected in protocol['expert_sha256'].items():assert sha(Path('checkpoints')/name)==expected
    with (OLD/'metrics.csv').open(encoding='utf-8-sig') as stream:
        previous={(r['scene'],r['method']):r for r in csv.DictReader(stream)}
    write_json(folder/'protocol.json',{'source_checkpoint_sha256':sha(checkpoint),'selected_step':payload['step'],
        'sequences':['000','011','015','020'],'frames':[14,20],'total_frames':28,'pairs':24,'crop':4,'standard_only':True,
        'expert_sha256':protocol['expert_sha256'],'previous_metrics_sha256':sha(OLD/'metrics.csv'),
        'previous_reference_map_sha256':{scene:sha(OLD/f'{scene}_weights.npz') for scene in ['000','011','015','020']},
        'reuse':'pure PP/uniform50/Real/temporal-v1 exact prior rows and time maps; GT candidate reference scores reused',
        'new_metrics':'new LPIPS-network reconstruction and its average with fixed old temporal weights',
        'limits':'previously inspected REDS4, route-training isolated only; frozen once, no full benchmark or blind claim'})
    model=DirectWeightRouter().to(device);model.load_state_dict(payload['state_dict']);model.eval()
    pp=load_basicvsr_pp('checkpoints/basicvsr_plusplus_reds4.pth',device);gan=load_realesrgan('checkpoints/RealESRGAN_x4plus.pth',device)
    evaluator=LPIPSEvaluator(device);rows=[]
    for scene in ['000','011','015','020']:
        names=[f'{i:08d}.png' for i in range(14,21)]
        low=np.stack([read_rgb(Path('data/REDS4/sharp_bicubic')/scene/f) for f in names])
        gt=np.stack([read_rgb(Path('data/REDS4/GT')/scene/f) for f in names])
        s=infer_basicvsr_pp(pp,low,device);g=infer_realesrgan(gan,low,device,use_amp=False)
        baseline=evaluate_sequence(s,gt,crop=4)
        assert all(abs(baseline[k]-float(previous[scene,'basicvsr_pp'][k]))<1e-5 for k in ['psnr','ssim'])
        h,w=gt.shape[1:3];up=np.stack([cv2.resize(im,(w,h),interpolation=cv2.INTER_CUBIC) for im in low])
        weight=predict_direct(model,encode_pairs(up,s,g),device)
        with np.load(OLD/f'{scene}_weights.npz') as cache:
            temporal=cache['temporal'];scores=cache['scores']
        maps={'lpips':weight,'temporal':temporal,'average':(weight+temporal)/2}
        current=[]
        for method in METHODS:
            if method in ['lpips','average']:
                pred=s+maps[method][None,...,None]*(g-s)
                values=evaluate_sequence(pred,gt,crop=4);values.update(metric_values(pred,gt,evaluator,device))
            else:values={k:float(previous[scene,method][k]) for k in ['psnr','ssim','lpips','tlpips_error']}
            row={'scene':scene,'start':14,'method':method,'temporal_control':'direct_v1_frozen',
                **{k:values[k] for k in ['psnr','ssim','lpips','tlpips_error']}}
            if args.high_reference_only:row['experiment_label']='high_reference_only'
            rows.append(row);current.append(row)
        np.savez_compressed(folder/f'{scene}_weights.npz',**maps,scores=scores)
        plot({'scene':scene,'start':14,'gt':gt,'scores':scores},current,maps,folder=folder,validation=False)
        with (folder/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        print('LPIPS-only REDS4',scene,flush=True)
    aggregate={m:{k:float(np.mean([r[k] for r in rows if r['method']==m])) for k in ['psnr','ssim','lpips','tlpips_error']} for m in METHODS}
    write_json(folder/'summary.json',{'metrics':aggregate,'scope':'28 frozen course frames, only LPIPS network updated; temporal control reused',
        'lpips_beats_PP_and_uniform':all(aggregate['lpips']['lpips']<aggregate[b]['lpips'] for b in ['basicvsr_pp','uniform50'])})
    assert sha(checkpoint)==json.loads((folder/'protocol.json').read_text())['source_checkpoint_sha256']


if __name__=='__main__':main()

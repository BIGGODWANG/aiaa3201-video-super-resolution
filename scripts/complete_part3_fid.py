"""Reconstruct fixed FP32 expert outputs, use frozen masks, add same-protocol FID."""
import os
os.environ.setdefault('USE_TF','0')
os.environ.setdefault('MPLCONFIGDIR','tmp/matplotlib_part3_fid')
from pathlib import Path
import csv,hashlib,json,time
import cv2,numpy as np,torch
from vsr_project.basicvsr_pp import load_basicvsr_pp,infer_basicvsr_pp
from vsr_project.tecogan import load_tecogan,infer_tecogan
from vsr_project.io import read_rgb
from vsr_project.metrics import evaluate_sequence
from vsr_project.perceptual_metrics import FIDEvaluator

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    torch.set_num_threads(2);cv2.setNumThreads(1);device=torch.device('cuda');out=Path('results/part3_fid_complete');out.mkdir(exist_ok=True)
    models={'basicvsr_pp':load_basicvsr_pp(Path('checkpoints/basicvsr_plusplus_reds4.pth'),device),'tecogan':load_tecogan(Path('checkpoints/TecoGAN_official_x4.pth'),device)}
    for folder in ['vgg_hard_route_v2','vgg_hard_reds_val_v2']:
        target=out/(folder+'.json')
        if target.exists() and json.loads(target.read_text()).get('complete'):continue
        base=Path('results')/folder;protocol=json.loads((base/'protocol.json').read_text());is_val='reds_val' in folder
        data=Path('data/reds_val_part12' if is_val else 'data/REDS4');lrdir=data/('LR' if is_val else 'sharp_bicubic')
        assert sha(Path('checkpoints/basicvsr_plusplus_reds4.pth'))==protocol['weights_sha256']['basicvsr_pp']
        assert sha(Path('checkpoints/TecoGAN_official_x4.pth'))==protocol['weights_sha256']['tecogan']
        methods=['basicvsr_pp','tecogan','vgg_hard','vgg_hard_semantic'];fids={m:FIDEvaluator(device) for m in methods};checks=[];count=0;tick=time.time()
        for scene in protocol['scenes']:
            start=protocol['frame_ranges'][scene][0] if is_val else 14
            lr=np.stack([read_rgb(lrdir/scene/f'{i:08d}.png') for i in range(start,start+7)])
            gt=np.stack([read_rgb(data/'GT'/scene/f'{i:08d}.png') for i in range(start,start+7)])
            pp=infer_basicvsr_pp(models['basicvsr_pp'],lr,device,use_amp=False);teco=infer_tecogan(models['tecogan'],lr,device,use_amp=False)
            mp=base/scene/'maps.npz';maps=np.load(mp)
            raw=maps['raw_tecogan_selector'];sem=maps['semantic_tecogan_selector']
            assert np.array_equal(raw,maps['uncertainty']>.1)
            assert np.array_equal(sem,raw & maps['eligible'] & ~maps['protected'])
            predictions={'basicvsr_pp':pp,'tecogan':teco,'vgg_hard':np.where(raw[...,None],teco,pp),'vgg_hard_semantic':np.where(sem[...,None],teco,pp)}
            old=list(csv.DictReader((base/'metrics.csv').open()))
            for method,pred in predictions.items():
                previous=next(r for r in old if r['scene']==scene and r['method']==method)
                now=evaluate_sequence(pred,gt,crop=4)
                assert abs(now['psnr']-float(previous['psnr']))<1e-4,(scene,method,now['psnr'],previous['psnr'])
                assert abs(now['ssim']-float(previous['ssim']))<1e-6
                fids[method].update(pred[:,4:-4,4:-4],gt[:,4:-4,4:-4],batch_size=2)
                checks.append({'scene':scene,'method':method,'psnr_delta':now['psnr']-float(previous['psnr']),'ssim_delta':now['ssim']-float(previous['ssim']),'raw_float_sha256':hashlib.sha256(pred.tobytes()).hexdigest(),'masks_sha256':sha(mp)})
            count+=7;print(folder,scene,count,'frames',round(time.time()-tick,1),flush=True)
        result={'complete':True,'dataset':folder,'targets':count,'fid':{m:fids[m].compute() for m in methods},'protocol':'Same FP32 expert outputs; frozen saved Boolean masks; RGB HR crop4; direct float32 reconstructed arrays before PNG/MP4 encoding; FID input converted through existing normalize=True torchmetrics 2048D protocol; no MP4 decoding or center-only proxy','sample_warning':'small correlated sample FID, not pooled across datasets','metrics_reproduction_checks':checks,'source_protocol_sha256':sha(base/'protocol.json'),'weight_sha256':{k:sha(Path('checkpoints')/name) for k,name in [('basicvsr_pp','basicvsr_plusplus_reds4.pth'),('tecogan','TecoGAN_official_x4.pth')]}}
        assert count==protocol['targets'] and all(np.isfinite(v) for v in result['fid'].values())
        target.write_text(json.dumps(result,indent=2));print('FID',folder,result['fid'],flush=True)
        del fids;torch.cuda.empty_cache()
if __name__=='__main__':main()

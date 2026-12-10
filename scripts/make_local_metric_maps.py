"""Fixed-frame patch metric comparisons; no pixelwise LPIPS/FID claims or model tuning."""
import os
os.environ.setdefault('USE_TF','0')
import csv,json
from pathlib import Path
import numpy as np,cv2,torch
from PIL import Image,ImageDraw,ImageFont
from vsr_project.basicvsr_pp import load_basicvsr_pp,infer_basicvsr_pp
from vsr_project.realesrgan import load_realesrgan,infer_realesrgan
from vsr_project.semantic_regions import SemanticRegions
from vsr_project.uncertainty_fusion import CalibratedFusion
from vsr_project.perceptual_metrics import LPIPSEvaluator
from vsr_project.metrics import psnr,ssim
from vsr_project.io import read_rgb
from evaluate_complete_fusion import stress

OUT=Path('results/part3_complete/gate_audit_heldout56/local_metric_maps')
NAMES=['PSNR','SSIM','LPIPS','Temporal LPIPS error']
TOL=[.01,.0001,.0001,.0001]


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4);cv2.setNumThreads(2)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pp=load_basicvsr_pp('checkpoints/basicvsr_plusplus_reds4.pth',device)
    gan=load_realesrgan('checkpoints/RealESRGAN_x4plus.pth',device)
    fuse=CalibratedFusion('checkpoints/calibrated_risk_gate_v2.pt',device,SemanticRegions(device))
    evaluator=LPIPSEvaluator(device)
    low=np.stack([read_rgb(p) for p in sorted(Path('data/REDS4/sharp_bicubic/000').glob('*.png'))[14:21]])
    gt=np.stack([read_rgb(p) for p in sorted(Path('data/REDS4/GT/000').glob('*.png'))[14:21]])
    rows=[];summary={}
    for mode in ['clean','stress']:
        inputs=low if mode=='clean' else stress(low,np.random.default_rng(20261206))
        stable=infer_basicvsr_pp(pp,inputs,device)
        generated=infer_realesrgan(gan,inputs,device,use_amp=False)
        full=[];prev=None;weight=None
        for i in range(4):
            f,m=fuse.frame(inputs[i],stable[i],generated[i],prev,weight)
            full.append(f);prev=inputs[i];weight=m['weight']
        preds={'BasicVSR++':stable,'Real-ESRGAN':generated,'50% mix':(stable+generated)/2,'Full system':np.stack(full)}
        h,w=gt.shape[1:3];ys=np.linspace(4,h-4,int(np.ceil((h-8)/64))+1,dtype=int)
        xs=np.linspace(4,w-4,int(np.ceil((w-8)/64))+1,dtype=int)
        values={}
        # Group equal patch shapes for exact batches without resizing or padding.
        groups={}
        for iy in range(len(ys)-1):
            for ix in range(len(xs)-1):
                y0,y1=ys[iy:iy+2];x0,x1=xs[ix:ix+2]
                groups.setdefault((y1-y0,x1-x0),[]).append((iy,ix,y0,y1,x0,x1))
        for method,frames in preds.items():
            v=np.zeros((4,len(ys)-1,len(xs)-1))
            for positions in groups.values():
                patches=lambda seq,t:np.stack([seq[t,y0:y1,x0:x1] for _,_,y0,y1,x0,x1 in positions])
                p,t=patches(frames,3),patches(gt,3)
                lp=evaluator.pairwise(p,t)
                temporal=np.abs(evaluator.pairwise(p,patches(frames,2))-evaluator.pairwise(t,patches(gt,2)))
                for j,(iy,ix,*_) in enumerate(positions):
                    v[:,iy,ix]=[psnr(p[j],t[j]),ssim(p[j],t[j]),lp[j],temporal[j]]
            values[method]=v
        deltas={name:(v-values['BasicVSR++'])*np.array([1,1,-1,-1])[:,None,None] for name,v in values.items() if name!='BasicVSR++'}
        font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
        small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',16)
        canvas=Image.new('RGB',(1550,1450),'white');draw=ImageDraw.Draw(canvas)
        draw.text((15,12),f'多指标局部效果｜REDS4 000/17｜'+('正常输入' if mode=='clean' else '受损输入'),font=font,fill='black')
        draw.text((15,44),'每格约60×64像素；所有结果相对BasicVSR++。绿＝改善，红＝恶化，灰＝变化很小。',font=small,fill='black')
        draw.text((15,72),'这是固定候选结果的局部评分，不是逐像素真值选区，也不是寻找最佳权重。',font=small,fill='#555555')
        summary[mode]={}
        for col,(method,diff) in enumerate(deltas.items()):
            summary[mode][method]={}
            for metric in range(4):
                d=diff[metric];good=d>TOL[metric];bad=d< -TOL[metric]
                rgb=np.full((*d.shape,3),[220,222,225],np.uint8)
                rgb[good]=[48,163,96];rgb[bad]=[217,73,69]
                x=15+col*512;y=115+metric*322
                title=['Real-ESRGAN单独使用','两个专家各占50%','现有完整融合'][col]
                draw.text((x,y),f'{NAMES[metric]}｜{title}',font=font,fill='black')
                canvas.paste(Image.fromarray(rgb).resize((496,278),Image.Resampling.NEAREST),(x,y+32))
                summary[mode][method][NAMES[metric]]={'improved_patches':int(good.sum()),'worsened_patches':int(bad.sum()),'patches':d.size,'mean_delta':float(d.mean()),'neutral_tolerance':TOL[metric]}
                for iy in range(d.shape[0]):
                    for ix in range(d.shape[1]):rows.append({'mode':mode,'method':method,'metric':NAMES[metric],'row':iy,'col':ix,'improvement':float(d[iy,ix]),'tolerance':TOL[metric]})
        draw.text((15,1410),'时间项只比较第16→17帧；LPIPS按图块独立计算，与整帧LPIPS数值不等价。FID不能局部化。',font=small,fill='#444444')
        canvas.save(OUT/(mode+'_metrics_zh.png'))
        np.savez_compressed(OUT/(mode+'_maps.npz'),**{k:v for k,v in deltas.items()},ys=ys,xs=xs)
        print(mode,json.dumps(summary[mode]),flush=True)
    with (OUT/'patch_metrics.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    (OUT/'verification.json').write_text(json.dumps({'complete':True,'target':'000/17','temporal_pair':[16,17],'training':False,'patch_metrics_not_pixel_metrics':True,'thresholds_fixed_before_results':TOL},indent=2))


if __name__=='__main__':main()

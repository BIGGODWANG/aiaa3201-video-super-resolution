"""Inspect actual clip-router selections against paired metric outcomes; no retraining."""
import os
os.environ.setdefault('USE_TF','0')
import csv,json
from pathlib import Path
import cv2,numpy as np,torch
from PIL import Image,ImageDraw,ImageFont
from vsr_project.basicvsr_pp import load_basicvsr_pp,infer_basicvsr_pp
from vsr_project.realesrgan import load_realesrgan,infer_realesrgan
from vsr_project.perceptual_metrics import LPIPSEvaluator
from evaluate_perceptual_router import reserved_clips
from evaluate_complete_fusion import stress

ROOT=Path('results/perceptual_router_clip_v2');OUT=ROOT/'selection_audit'


def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(4);cv2.setNumThreads(2)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pp=load_basicvsr_pp('checkpoints/basicvsr_plusplus_reds4.pth',device)
    gan=load_realesrgan('checkpoints/RealESRGAN_x4plus.pth',device);evaluator=LPIPSEvaluator(device)
    rng=np.random.default_rng(20261210);rows=[]
    for scene,start,clean,gt in reserved_clips():
        for mode in ['clean','stress']:
            low=clean if mode=='clean' else stress(clean,rng)
            s=infer_basicvsr_pp(pp,low,device);g=infer_realesrgan(gan,low,device,use_amp=False)
            weights=np.load(ROOT/'reserved_evaluation'/f'{scene}_{start}_{mode}_weights.npz')['learned']
            assert np.array_equal(weights,np.repeat(weights[:1],7,axis=0))
            h,w=gt.shape[1:3];ys=np.linspace(0,h,int(np.ceil(h/64))+1,dtype=int);xs=np.linspace(0,w,int(np.ceil(w/64))+1,dtype=int)
            groups={};shape=(len(ys)-1,len(xs)-1)
            for iy in range(shape[0]):
                for ix in range(shape[1]):
                    y0,y1=ys[iy:iy+2];x0,x1=xs[ix:ix+2];y0=max(4,y0);y1=min(h-4,y1);x0=max(4,x0);x1=min(w-4,x1)
                    groups.setdefault((y1-y0,x1-x0),[]).append((iy,ix,y0,y1,x0,x1))
            scores=np.zeros((2,3,*shape));choices=np.zeros(shape,int)
            for positions in groups.values():
                patches=lambda seq:np.stack([seq[:,y0:y1,x0:x1] for _,_,y0,y1,x0,x1 in positions])
                a,b,t=patches(s),patches(g),patches(gt)
                gt_change=evaluator.pairwise(t[:,1:].reshape(-1,*t.shape[2:]),t[:,:-1].reshape(-1,*t.shape[2:])).reshape(len(t),6)
                for j,weight in enumerate([0,.5,1]):
                    pred=a+weight*(b-a)
                    spatial=evaluator.pairwise(pred.reshape(-1,*pred.shape[2:]),t.reshape(-1,*t.shape[2:])).reshape(len(t),7).mean(axis=1)
                    temporal=np.abs(evaluator.pairwise(pred[:,1:].reshape(-1,*pred.shape[2:]),pred[:,:-1].reshape(-1,*pred.shape[2:])).reshape(len(t),6)-gt_change).mean(axis=1)
                    for k,(iy,ix,y0,y1,x0,x1) in enumerate(positions):
                        scores[:,j,iy,ix]=[spatial[k],temporal[k]]
                        choices[iy,ix]=int(round(float(weights[3,y0:y1,x0:x1].mean())*2))
            gains=scores[:,0,None]-scores
            feasible=(gains[0]>1e-4)&(gains[1]>1e-4)
            score=np.minimum(gains[0]/(scores[0,0,None]+.03),gains[1]/(scores[1,0,None]+.01))
            score=np.where(feasible,score,-np.inf);oracle_idx=np.argmax(score,axis=0);oracle_idx[~feasible.any(axis=0)]=0
            effect=np.full((*shape,3),[220,222,225],np.uint8)
            for iy in range(shape[0]):
                for ix in range(shape[1]):
                    j=choices[iy,ix];selected=j>0
                    gs,gtm=gains[:,j,iy,ix];good_s=gs>1e-4;good_t=gtm>1e-4
                    label='unselected'
                    if selected:
                        label='both' if good_s and good_t else ('spatial_only' if good_s else ('temporal_only' if good_t else 'neither'))
                        effect[iy,ix]={'both':[45,160,85],'spatial_only':[230,170,45],'temporal_only':[65,120,220],'neither':[215,60,65]}[label]
                    rows.append({'scene':scene,'start':start,'mode':mode,'row':iy,'col':ix,'weight':j/2,
                                 'outcome':label,'spatial_gain':float(gs),'temporal_gain':float(gtm),
                                 'joint_opportunity':bool(feasible[:,iy,ix].any()),'joint_oracle_weight':oracle_idx[iy,ix]/2,
                                 'uniform_half_both_improve':bool(feasible[1,iy,ix])})
            font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',20)
            canvas=Image.new('RGB',(1010,790),'white');draw=ImageDraw.Draw(canvas)
            draw.text((15,8),f'新双指标网络｜{scene}/{start}｜'+('正常' if mode=='clean' else '受损'),font=font,fill='black')
            from make_perceptual_weight_oracles import color
            images=[np.uint8(gt[3]*255+.5),color(oracle_idx/2),color(choices/2),effect]
            titles=['参考帧','GT参照：同时改善的候选权重','新网络实际权重（深色＝较大）','实际选中后的双指标效果']
            for i,(rgb,title) in enumerate(zip(images,titles)):
                x=10+(i%2)*500;y=45+(i//2)*330
                draw.text((x,y),title,font=font,fill='black')
                canvas.paste(Image.fromarray(rgb).resize((490,280),Image.Resampling.NEAREST),(x,y+32))
            draw.text((10,710),'绿：两项都改善；黄：仅LPIPS；蓝：仅时间；红：两项均未明显改善。',font=font,fill='black')
            draw.text((10,738),'灰：未选。图块阈值1e-4；GT权重仅作诊断，不用于新网络推理。',font=font,fill='black')
            canvas.save(OUT/f'{scene}_{start}_{mode}.png')
            np.savez_compressed(OUT/f'{scene}_{start}_{mode}_scores.npz',scores=scores,choices=choices,oracle=oracle_idx,ys=ys,xs=xs)
            print(scene,start,mode,'audited',flush=True)
    with (OUT/'patches.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary={}
    for scene in ['all','container','city']:
        for mode in ['clean','stress']:
            subset=[r for r in rows if r['mode']==mode and (scene=='all' or r['scene']==scene)]
            selected=[r for r in subset if r['weight']>0]
            summary[scene+'/'+mode]={'patches':len(subset),'selected':len(selected),
                'outcomes':{label:sum(r['outcome']==label for r in selected) for label in ['both','spatial_only','temporal_only','neither']},
                'joint_opportunity':sum(r['joint_opportunity'] for r in subset),
                'missed_joint_opportunity':sum(r['joint_opportunity'] and r['weight']==0 for r in subset),
                'uniform_half_both_improve':sum(r['uniform_half_both_improve'] for r in subset)}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2,default=int));print(json.dumps(summary,default=int),flush=True)


if __name__=='__main__':main()

"""Fixed candidate-grid perceptual/temporal oracle weights versus frozen gate; diagnostic only."""
import os
os.environ.setdefault('USE_TF','0')
import json,hashlib
from pathlib import Path
import cv2,numpy as np,torch
from PIL import Image,ImageDraw,ImageFont
from vsr_project.basicvsr_pp import load_basicvsr_pp,infer_basicvsr_pp
from vsr_project.realesrgan import load_realesrgan,infer_realesrgan
from vsr_project.semantic_regions import SemanticRegions
from vsr_project.uncertainty_fusion import CalibratedFusion,feature_map
from vsr_project.perceptual_metrics import LPIPSEvaluator
from vsr_project.io import read_rgb
from evaluate_complete_fusion import stress

OUT=Path('results/part3_complete/gate_audit_heldout56/perceptual_weight_oracles')
WEIGHTS=np.linspace(0,1,11,dtype=np.float32)


def color(values):
    low=np.array([247,250,255]);high=np.array([9,55,130])
    return np.uint8(low+(high-low)*np.clip(values,0,1)[...,None])


def render(gt,maps,path,mode):
    canvas=Image.new('RGB',(1330,1200),'white');draw=ImageDraw.Draw(canvas)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',23)
    small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
    canvas.paste(Image.fromarray(np.uint8(np.clip(gt*255+.5,0,255))).resize((320,180)),(15,12))
    lines=[f'REDS4 000/17｜'+('正常输入' if mode=='clean' else '受损输入'),
           '颜色越深，Real-ESRGAN占比越大；统一色标0～1。',
           '前两图看真值搜索：0、0.1、…、1，仅作诊断。',
           '每格约60×64像素；后两图是原像素权重的格内平均。',
           '时间项：16→17帧使用相同候选比例，不搜索逐帧跳变。']
    for i,line in enumerate(lines):draw.text((355,18+i*34),line,font=font if i==0 else small,fill='black')
    titles=['① 局部LPIPS最小的候选权重（看答案）','② 局部时间LPIPS误差最小的权重（看答案）',
            '③ 旧门控原始权重（未加语义规则/平滑）','④ 旧系统最终实际权重（供对照）']
    for i,(title,m) in enumerate(zip(titles,maps)):
        x=15+(i%2)*660;y=220+(i//2)*440
        draw.text((x,y),title,font=font,fill='black')
        draw.text((x,y+32),f'平均 {m.mean():.4f}；最大 {m.max():.4f}',font=small,fill='#555555')
        canvas.paste(Image.fromarray(color(m)).resize((640,360),Image.Resampling.NEAREST),(x,y+62))
    bar=np.broadcast_to(color(np.linspace(0,1,600)[None,:]),(20,600,3)).copy()
    canvas.paste(Image.fromarray(bar),(355,1110))
    for v in [0,.25,.5,.75,1]:draw.text((350+int(v*600),1132),f'{v:g}',font=small,fill='black')
    draw.text((15,1170),'零＝只用BasicVSR++；一＝只用Real-ESRGAN。图块最优不等于整帧/全视频最优，也不代表可部署。',font=small,fill='#444444')
    canvas.save(path)


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4);cv2.setNumThreads(2)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    gate=Path('checkpoints/calibrated_risk_gate_v2.pt')
    digest=hashlib.file_digest(gate.open('rb'),'sha256').hexdigest()
    pp=load_basicvsr_pp('checkpoints/basicvsr_plusplus_reds4.pth',device)
    gan=load_realesrgan('checkpoints/RealESRGAN_x4plus.pth',device)
    fuser=CalibratedFusion(gate,device,SemanticRegions(device))
    evaluator=LPIPSEvaluator(device)
    lr=np.stack([read_rgb(p) for p in sorted(Path('data/REDS4/sharp_bicubic/000').glob('*.png'))[14:21]])
    gt=np.stack([read_rgb(p) for p in sorted(Path('data/REDS4/GT/000').glob('*.png'))[14:21]])
    h,w=gt.shape[1:3]
    ys=np.linspace(4,h-4,13,dtype=int);xs=np.linspace(4,w-4,21,dtype=int)
    groups={}
    for iy in range(12):
        for ix in range(20):
            y0,y1=ys[iy:iy+2];x0,x1=xs[ix:ix+2]
            groups.setdefault((y1-y0,x1-x0),[]).append((iy,ix,y0,y1,x0,x1))
    summary={}
    for mode in ['clean','stress']:
        inputs=lr if mode=='clean' else stress(lr,np.random.default_rng(20261206))
        s=infer_basicvsr_pp(pp,inputs,device);g=infer_realesrgan(gan,inputs,device,use_amp=False)
        prev=None;previous_weight=None
        for i in range(4):
            _,maps=fuser.frame(inputs[i],s[i],g[i],prev,previous_weight)
            prev=inputs[i];previous_weight=maps['weight']
        feats,_=feature_map(inputs[3],s[3],g[3],inputs[2])
        with torch.inference_mode():
            prediction=fuser.model(torch.from_numpy(feats.reshape(-1,10)).to(device)).reshape(h,w,4)
            alpha=prediction[...,3].sigmoid().cpu().numpy()
        raw=alpha*np.clip((maps['probability']-.5)*2,0,1)
        prior=np.load(OUT.parent/'selection_comparison'/mode/'diagnostic_maps.npz')
        assert np.array_equal(prior['weight'],maps['weight'])
        scores=np.zeros((2,11,12,20),np.float64)
        for positions in groups.values():
            patches=lambda frames,t:np.stack([frames[t,y0:y1,x0:x1] for _,_,y0,y1,x0,x1 in positions])
            a,b=patches(s,3),patches(g,3)
            a0,b0=patches(s,2),patches(g,2)
            target=patches(gt,3);target0=patches(gt,2)
            gt_change=evaluator.pairwise(target,target0)
            for j,weight in enumerate(WEIGHTS):
                current=a+weight*(b-a);previous=a0+weight*(b0-a0)
                spatial=evaluator.pairwise(current,target)
                temporal=np.abs(evaluator.pairwise(current,previous)-gt_change)
                for k,(iy,ix,*_) in enumerate(positions):scores[:,j,iy,ix]=[spatial[k],temporal[k]]
        # Exact candidate minimum, selecting the smallest weight when scores tie.
        indices=np.argmin(scores,axis=1);oracle=WEIGHTS[indices]
        assert np.all(np.take_along_axis(scores,indices[:,None],axis=1)[:,0]<=scores[:,0]+1e-10)
        raw_grid=np.zeros((12,20));final_grid=np.zeros_like(raw_grid)
        for positions in groups.values():
            for iy,ix,y0,y1,x0,x1 in positions:
                raw_grid[iy,ix]=raw[y0:y1,x0:x1].mean()
                final_grid[iy,ix]=maps['weight'][y0:y1,x0:x1].mean()
        np.savez_compressed(OUT/(mode+'_weights.npz'),spatial=oracle[0],temporal=oracle[1],
                            gate_raw=raw_grid,gate_final=final_grid,scores=scores,candidates=WEIGHTS,ys=ys,xs=xs,
                            raw_pixel_weights=raw,final_pixel_weights=maps['weight'])
        render(gt[3],[oracle[0],oracle[1],raw_grid,final_grid],OUT/(mode+'_weights_zh.png'),mode)
        summary[mode]={name:{'mean':float(v.mean()),'max':float(v.max()),'nonzero_patches':int((v>0).sum())}
                       for name,v in zip(['lpips_oracle','temporal_oracle','gate_raw','gate_final'],[oracle[0],oracle[1],raw_grid,final_grid])}
        print(mode,json.dumps(summary[mode]),flush=True)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    (OUT/'protocol.json').write_text(json.dumps({'target':'000/17','temporal_pair':[16,17],
        'candidates':WEIGHTS.tolist(),'oracle_uses_gt':True,'temporal_candidate_same_for_both_frames':True,
        'patches':240,'raw_gate':'alpha * clip(2*(probability-0.5),0,1), before semantic masks and smoothing',
        'gate_hash_unchanged':hashlib.file_digest(gate.open('rb'),'sha256').hexdigest()==digest,
        'exact_match_previous_final_weights':True,'oracle_candidate_dominance_checked':True,
        'training':False,'complete':True},indent=2))


if __name__=='__main__':main()

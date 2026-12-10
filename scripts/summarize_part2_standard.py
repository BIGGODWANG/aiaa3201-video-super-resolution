"""Part 2 review visuals, explicitly separating historical and corrected measurements."""
import os
os.environ.setdefault('MPLCONFIGDIR','tmp/matplotlib_part2')
os.environ.setdefault('USE_TF','0')
import csv,json
from pathlib import Path
import cv2,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('results/part2_standard_v2')
def read(p):
    with Path(p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def panel(b,text):
    b=cv2.resize(b,(640,360),interpolation=cv2.INTER_AREA)
    out=np.zeros((394,640,3),np.uint8);out[34:]=b
    cv2.putText(out,text,(12,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
    return out

def wild(case):
    dest=ROOT/'wild'/case
    meta=json.loads((Path('results/wild_refresh')/case/'manifest.json').read_text())
    caps=[cv2.VideoCapture(str(p)) for p in [Path(meta['source']),Path('results/wild_refresh')/case/'bicubic.mp4',dest/'edvr.mp4',dest/'tecogan.mp4']]
    writer=cv2.VideoWriter(str(dest/'part2_comparison.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),meta['fps'],(1280,788));assert writer.isOpened()
    center=meta['frames']//2
    try:
        for i in range(meta['frames']):
            imgs=[]
            for cap in caps:
                ok,b=cap.read();assert ok
                imgs.append(b)
            if meta.get('rotation_ccw_degrees',0)==90:imgs[0]=cv2.rotate(imgs[0],cv2.ROTATE_90_COUNTERCLOCKWISE)
            labels=['Camera observation (NOT ground truth)','Part 1: Bicubic','Part 2: EDVR, official weights','Part 2: TecoGAN, raw recurrent state']
            tiles=[panel(b,t) for b,t in zip(imgs,labels)]
            writer.write(np.vstack([np.hstack(tiles[:2]),np.hstack(tiles[2:])]))
            if i==center:
                # Use the new lossless representative exports for model detail.
                imgs[2]=cv2.imread(str(dest/'center_edvr.png'));imgs[3]=cv2.imread(str(dest/'center_tecogan.png'))
                tiles=[panel(b,t) for b,t in zip(imgs,labels)]
                cv2.imwrite(str(dest/'part2_center.png'),np.vstack([np.hstack(tiles[:2]),np.hstack(tiles[2:])]))
        assert all(not c.read()[0] for c in caps)
    finally:
        writer.release()
        for c in caps:c.release()
    check=cv2.VideoCapture(str(dest/'part2_comparison.mp4'));n=0
    while check.read()[0]:n+=1
    check.release();assert n==meta['frames']
    return {'case':case,'decoded_comparison_frames':n,'reference':'none','center_index':center,'panel_display_size':[640,360]}

def figures():
    old=read('results/reds4_full/metrics_per_sequence.csv')
    new=read('results/part2_tecogan_reds4_raw_v2/metrics_per_sequence.csv')
    methods=['bicubic','compact_edsr','edvr','tecogan'];names=['Bicubic','Compact EDSR','EDVR','TecoGAN raw-state v2']
    colors=['#c0c7cd','#9daeb6','#57899c','#c28e64']
    for scene in ['000','011','015','020']:
        rows=[next(r for r in (new if m=='tecogan' else old) if r['sequence']==scene and r['method']==m) for m in methods]
        fig,axes=plt.subplots(2,2,figsize=(11,7));fig.suptitle(f'Part 2 | REDS4 {scene} | frames 0-99, 100 paired GT targets')
        for ax,key,title in zip(axes.flat,['psnr','ssim','lpips','tlpips_error'],['PSNR (higher)','SSIM (higher)','LPIPS (lower)','Temporal LPIPS error (lower)']):
            vals=[float(r[key]) for r in rows];ax.barh(names,vals,color=colors);ax.invert_yaxis();ax.set_title(title);ax.set_xlim(0,max(vals)*1.25)
            for i,v in enumerate(vals):ax.text(v+max(vals)*.02,i,f'{v:.5f}',va='center',fontsize=9)
        fig.subplots_adjust(left=.22,right=.98,bottom=.15,top=.88,wspace=.9,hspace=.4)
        fig.text(.04,.035,'Standard bicubic x4 input, RGB, HR crop 4. Reference: corresponding GT at every scored frame.\nTecoGAN v2: newly inferred raw state, AMP; other methods: historical unchanged protocol CSV.\nTemporal error compares adjacent LPIPS distances to GT; it does not establish absence of flicker.',fontsize=9)
        fig.savefig(ROOT/f'reds4_{scene}_part2_metrics.png',dpi=150);plt.close(fig)

def unpaired():
    import torch
    from vsr_project.perceptual_metrics import LPIPSEvaluator
    torch.set_num_threads(4);evaluator=LPIPSEvaluator(torch.device('cuda'));rows=[]
    for case in ['selfie','keyboard','plant']:
        meta=json.loads((Path('results/wild_refresh')/case/'manifest.json').read_text())
        for method in ['bicubic','edvr','tecogan']:
            path=(Path('results/wild_refresh')/case if method=='bicubic' else ROOT/'wild'/case)/(method+'.mp4')
            cap=cv2.VideoCapture(str(path));frames=[]
            while True:
                ok,b=cap.read()
                if not ok:break
                frames.append(cv2.cvtColor(cv2.resize(b,(256,144),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB))
            cap.release();assert len(frames)==meta['frames']
            x=np.stack(frames).astype(np.float32)/255
            distance=evaluator.pairwise(x[1:],x[:-1],batch_size=8)
            rows.append({'case':case,'method':method,'frames':len(x),'pairs':len(x)-1,'adjacent_lpips_256':float(distance.mean()),'source':path.as_posix()})
    with (ROOT/'wild_adjacent_lpips.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (ROOT/'wild_metric_protocol.json').write_text(json.dumps({'reference':None,'protocol':'Decoded MP4 RGB, area resized to 256x144, AlexNet LPIPS on adjacent frames. Includes compression. Same preprocessing for all three methods.','interpretation':'Prediction-only change; affected by motion, occlusion, smoothing and encoding. Lower is not proof of better recovery or reduced flicker. No paired PSNR/SSIM/LPIPS-error/FID.'},indent=2))

def main():
    assert json.loads((ROOT/'complete.json').read_text())['complete']
    checks=[wild(c) for c in ['selfie','keyboard','plant']]
    (ROOT/'comparison_checks.json').write_text(json.dumps(checks,indent=2))
    figures()
    unpaired()
    print('Part 2 comparisons and per-video metric charts complete')
if __name__=='__main__':main()

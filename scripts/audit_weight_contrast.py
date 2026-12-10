"""Validation-only fixed monotone weight transforms; no retraining or test tuning."""
import os
os.environ.setdefault('USE_TF','0');os.environ.setdefault('MPLCONFIGDIR','tmp/matplotlib')
import csv,json
from pathlib import Path
import cv2,numpy as np,torch
from train_dense_reds import read_sample,metric_values,write_json,METHODS
from vsr_project.perceptual_metrics import LPIPSEvaluator
from vsr_project.metrics import evaluate_sequence

ROOT=Path('results/direct_weight_reds_v1');OUT=ROOT/'calibration_audit'
TRANSFORMS={'gain1.5':lambda w:1.5*w,'gain2':lambda w:2*w,
            'sqrt':lambda w:np.sqrt(w),'contrast2_pivot.25':lambda w:2*w-.25}


def transform(w,name):return np.rint(np.clip(TRANSFORMS[name](w),0,1)*10)/10


def render_sqrt():
    """Show all six validation videos, explicitly as validation-selected diagnostics."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    from plot_six_way_bars import draw
    from train_direct_weights import weight_panel
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.unicode_minus':False})
    folder=OUT/'sqrt_views';folder.mkdir(exist_ok=True)
    with (OUT/'metrics.csv').open(encoding='utf-8-sig') as stream:
        rows=[r for r in csv.DictReader(stream) if r['variant']=='sqrt']
    for path in sorted(Path('results/dense_reds_v1/cache').glob('validation_*.npz')):
        sample=read_sample(path);scene=str(sample['scene']);start=int(sample['start'])
        with np.load(ROOT/'validation'/f'{scene}_weights.npz') as data:
            maps={k:transform(data[k],'sqrt') for k in ['lpips','temporal']}
        maps['average']=(maps['lpips']+maps['temporal'])/2
        draw([r for r in rows if r['scene']==scene],folder/f'{scene}_bars.png',
             f'REDS验证诊断｜{scene}｜两网络各自sqrt增强后再平均',
             f'第{start}–{start+6}帧，64×64 LR裁剪；比较后选出的校准方案，非独立测试。',[(f'第{start+3}帧',sample['gt'][3])])
        weight_panel(sample,maps,folder/f'{scene}_weights.png',f'验证诊断｜REDS {scene} 第{start}–{start+6}帧｜sqrt增强并量化至十分位')
        with Image.open(folder/f'{scene}_bars.png') as a,Image.open(folder/f'{scene}_weights.png') as b:
            b=b.resize((a.width,round(b.height*a.width/b.width)))
            canvas=Image.new('RGB',(a.width,a.height+b.height),'white');canvas.paste(a,(0,0));canvas.paste(b,(0,a.height));canvas.save(folder/f'{scene}_combined.png')


def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(4);cv2.setNumThreads(2);device=torch.device('cuda')
    evaluator=LPIPSEvaluator(device)
    with (ROOT/'metrics.csv').open(encoding='utf-8-sig') as stream:
        previous=[r for r in csv.DictReader(stream) if r['split']=='validation']
    rows=[]
    for path in sorted(Path('results/dense_reds_v1/cache').glob('validation_*.npz')):
        sample=read_sample(path);scene=str(sample['scene'])
        with np.load(ROOT/'validation'/f'{scene}_weights.npz') as data:
            original={k:data[k] for k in ['lpips','temporal']}
        for variant in ['identity',*TRANSFORMS]:
            for r in previous:
                if r['scene']==scene and (variant=='identity' or r['method'] in METHODS[:3]):
                    rows.append({'scene':scene,'variant':variant,'method':r['method'],
                        **{k:float(r[k]) for k in ['psnr','ssim','lpips','tlpips_error']}})
            if variant=='identity':continue
            maps={k:transform(v,variant) for k,v in original.items()}
            maps['average']=(maps['lpips']+maps['temporal'])/2
            for name,w in maps.items():
                pred=sample['stable']+w[None,...,None]*(sample['generated']-sample['stable'])
                values=evaluate_sequence(pred,sample['gt'],crop=4);values.update(metric_values(pred,sample['gt'],evaluator,device))
                rows.append({'scene':scene,'variant':variant,'method':name,
                    **{k:values[k] for k in ['psnr','ssim','lpips','tlpips_error']}})
        print('calibration',scene,flush=True)
    with (OUT/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    aggregate={variant:{method:{k:float(np.mean([r[k] for r in rows if r['variant']==variant and r['method']==method]))
        for k in ['psnr','ssim','lpips','tlpips_error']} for method in METHODS} for variant in ['identity',*TRANSFORMS]}
    write_json(OUT/'summary.json',{'scope':'six validation crops, same weights and expert outputs, no training; fixed transforms before evaluation; no new test claims',
        'transforms':['identity','clip(1.5*w)','clip(2*w)','sqrt(w)','clip(2*w-.25)'],
        'inference':'transform each network map, clip 0..1, quantize .1, then average maps',
        'metrics':aggregate})
    print(json.dumps({v:{m:{k:aggregate[v][m][k] for k in ['lpips','tlpips_error']} for m in ['lpips','temporal','average']} for v in aggregate},indent=2))


if __name__=='__main__':main()

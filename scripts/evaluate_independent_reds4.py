"""Course REDS4 six-way evaluation, existing frozen 56-frame interval per condition."""
import os
os.environ.setdefault('USE_TF','0')
import json,csv,hashlib
from pathlib import Path
import cv2,numpy as np,torch
from vsr_project.independent_routers import SingleMetricRouter
from vsr_project.basicvsr_pp import load_basicvsr_pp,infer_basicvsr_pp
from vsr_project.realesrgan import load_realesrgan,infer_realesrgan
from vsr_project.perceptual_metrics import LPIPSEvaluator,compute_lpips_metrics
from vsr_project.metrics import evaluate_sequence
from vsr_project.io import read_rgb
from evaluate_complete_fusion import stress
from evaluate_independent_routers import predict
from report_six_way_fusion import render_weights,write_csv,METHODS,KEYS
from plot_six_way_bars import draw
import matplotlib.pyplot as plt

ROOT=Path('results/independent_routers_v1');OUT=ROOT/'reds4_six_way56'


def main():
    OUT.mkdir(exist_ok=True);(OUT/'bars').mkdir(exist_ok=True);(OUT/'weights').mkdir(exist_ok=True)
    torch.set_num_threads(4);cv2.setNumThreads(2);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.unicode_minus':False,'font.size':10})
    training=json.loads((ROOT/'training.json').read_text());models={}
    for name in ['lpips','temporal']:
        path=Path('checkpoints')/f'independent_{name}_router_v1.pt'
        assert hashlib.file_digest(path.open('rb'),'sha256').hexdigest()==training[name]['checkpoint_sha256']
        model=SingleMetricRouter().to(device);model.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['state_dict']);model.eval();models[name]=model
    pp=load_basicvsr_pp('checkpoints/basicvsr_plusplus_reds4.pth',device);gan=load_realesrgan('checkpoints/RealESRGAN_x4plus.pth',device)
    lpips=LPIPSEvaluator(device);rows=[];references={};max_reference_error=0
    with Path('results/part3_complete/reds4_heldout344_v2/rows.csv').open() as stream:
        old={(r['mode'],r['sequence'],int(r['start_frame']),r['method']):r for r in csv.DictReader(stream)}
    protocol={'dataset':'course REDS4','sequences':['000','011','015','020'],'frame_range':[14,27],
        'frames_per_condition':56,'conditions':['clean','stress'],'metrics':KEYS,'methods':METHODS,
        'training_performed':False,'scale':4,'crop':4,'color':'RGB','stress_seed':'20261206 + sequence number; stream origin 14',
        'scope':'retrospective research comparison on previously inspected held-out frames; not full REDS4 or Vimeo',
        'router_baseline':'BasicVSR++','weights':'frozen independent networks, arithmetic mean; seven-frame constant patches'}
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    for mode in ['clean','stress']:
        for scene in protocol['sequences']:
            rng=np.random.default_rng(20261206+int(scene))
            lows=sorted((Path('data/REDS4/sharp_bicubic')/scene).glob('*.png'))
            highs=sorted((Path('data/REDS4/GT')/scene).glob('*.png'))
            for start in [14,21]:
                lr=np.stack([read_rgb(p) for p in lows[start:start+7]]);gt=np.stack([read_rgb(p) for p in highs[start:start+7]])
                if mode=='stress':lr=stress(lr,rng)
                s=infer_basicvsr_pp(pp,lr,device);g=infer_realesrgan(gan,lr,device,use_amp=False)
                maps=predict(models,lr,s,g,device);shape=maps['average'].shape
                maps.update(basicvsr_pp=np.zeros(shape,np.float32),uniform50=np.full(shape,.5,np.float32),realesrgan=np.ones(shape,np.float32))
                current=[]
                for method in METHODS:
                    pred=s+maps[method][...,None]*(g-s)
                    values=evaluate_sequence(pred,gt,crop=4)
                    values.update(compute_lpips_metrics(pred[:,4:-4,4:-4],gt[:,4:-4,4:-4],device,batch_size=2,evaluator=lpips))
                    row={'scene':scene,'start':start,'mode':mode,'method':method,'frames':7,'pairs':6,**{k:values[k] for k in KEYS}}
                    if method in ['basicvsr_pp','realesrgan','uniform50']:
                        ref=old[mode,scene,start,'uniform_pp_gan' if method=='uniform50' else method]
                        for key in KEYS:
                            difference=abs(row[key]-float(ref[key]));max_reference_error=max(max_reference_error,difference)
                            assert difference<(1e-3 if key=='psnr' else 1e-4),(mode,scene,start,method,key,difference)
                    rows.append(row);current.append(row)
                references[scene,start]=gt[3]
                title=f'课程REDS4 / {scene} 第{start}–{start+6}帧｜'+('正常输入' if mode=='clean' else '受损输入')
                draw(current,OUT/'bars'/f'{scene}_{start}_{mode}.png',title,'每组7帧、6个相邻对；不是单张图片成绩。',[(f'对应中心参考帧：{scene}/{start+3}',gt[3])])
                render_weights(gt,maps,OUT/'weights'/f'{scene}_{start}_{mode}.png',title)
                np.savez_compressed(OUT/'weights'/f'{scene}_{start}_{mode}.npz',**{k:maps[k] for k in ['lpips','temporal','average']})
                write_csv(OUT/'per_clip_metrics.csv',rows)
                print(mode,scene,start,'complete',len(rows)//6*7,'/112 frames',flush=True)
    aggregate=[]
    for scene in ['all',*protocol['sequences']]:
        for mode in ['clean','stress']:
            group=[]
            for method in METHODS:
                selected=[r for r in rows if r['mode']==mode and r['method']==method and (scene=='all' or r['scene']==scene)]
                result={'scene':scene,'mode':mode,'method':method,'frames':7*len(selected),'pairs':6*len(selected),**{k:float(np.mean([r[k] for r in selected])) for k in KEYS}}
                group.append(result);aggregate.append(result)
            images=[(f'REDS4 {seq}/17（代表帧）',references[seq,14]) for seq in (['000','011'] if scene=='all' else [scene])]
            draw(group,OUT/f'{scene}_{mode}_bars.png','课程REDS4｜'+('四序列汇总' if scene=='all' else scene)+'｜'+('正常输入' if mode=='clean' else '受损输入'),
                 '每序列第14–27帧；'+('每组56帧、48相邻对。下方为代表帧，不是全部数据。' if scene=='all' else '每组14帧、12相邻对；下方为代表帧。'),images)
    write_csv(OUT/'aggregate.csv',aggregate)
    (OUT/'verification.json').write_text(json.dumps({'complete':True,'frames':112,'metric_rows':len(rows),'max_old_baseline_metric_difference':max_reference_error,
        'old_baseline_reproduction_passed':True,'no_training_or_model_selection':True},indent=2))


if __name__=='__main__':main()

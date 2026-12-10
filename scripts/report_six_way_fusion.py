"""Standard six-way, four-metric report from frozen independent-router outputs."""
import os
os.environ.setdefault('USE_TF','0')
import csv,json,hashlib
from pathlib import Path
import cv2,numpy as np,torch
from PIL import Image,ImageDraw,ImageFont,ImageOps
from train_perceptual_router import y4m_frames
from vsr_project.basicvsr_pp import load_basicvsr_pp,infer_basicvsr_pp
from vsr_project.realesrgan import load_realesrgan,infer_realesrgan
from vsr_project.perceptual_metrics import LPIPSEvaluator,compute_lpips_metrics
from vsr_project.metrics import evaluate_sequence
from evaluate_complete_fusion import stress
from make_perceptual_weight_oracles import color

ROOT=Path('results/independent_routers_v1');OUT=ROOT/'six_way_report'
METHODS=['basicvsr_pp','uniform50','realesrgan','lpips','temporal','average']
LABELS=['1. 纯BasicVSR++','2. 全图固定0.5融合','3. 纯Real-ESRGAN',
        '4. LPIPS网络权重融合','5. 时间LPIPS网络权重融合','6. 双网络权重均值融合']
KEYS=['psnr','ssim','lpips','tlpips_error']


def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def render_table(rows,path,title):
    rows=[next(r for r in rows if r['method']==name) for name in METHODS]
    canvas=Image.new('RGB',(1400,610),'white');d=ImageDraw.Draw(canvas)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',23);small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
    d.text((25,16),title,font=font,fill='black')
    d.text((25,53),f"每组{rows[0]['frames']}帧、{rows[0]['pairs']}个块内相邻对；×4、RGB、HR裁边4像素。",font=small,fill='#555555')
    columns=[25,510,710,920,1130,1380]
    d.rectangle((20,96,1380,147),fill='#e7edf5')
    for x,label in zip(columns,['方法','PSNR ↑ (dB)','SSIM ↑','LPIPS ↓','时间LPIPS误差 ↓']):d.text((x+8,108),label,font=small,fill='black')
    best={k:(max if k in ['psnr','ssim'] else min)(r[k] for r in rows) for k in KEYS}
    for i,(r,label) in enumerate(zip(rows,LABELS)):
        y=150+i*60;d.rectangle((20,y,1380,y+59),fill='#f5f7fa' if i%2==0 else 'white')
        d.text((32,y+16),label,font=font,fill='black')
        for j,k in enumerate(KEYS):
            value=r[k];text=f'{value:.3f}' if k=='psnr' else f'{value:.5f}'
            if abs(value-best[k])<1e-10:d.rectangle((columns[j+1]+1,y+2,columns[j+2]-2,y+57),fill='#dcf1e3')
            d.text((columns[j+1]+12,y+16),text,font=font,fill='#111111')
    d.text((25,525),'绿色格：该指标本表最优；没有把四个指标合成一个总分。',font=small,fill='#444444')
    d.text((25,556),'时间误差比较预测与GT的相邻帧LPIPS变化，不等同于纯闪烁；不包含七帧块之间的接头。',font=small,fill='#444444')
    canvas.save(path)


def render_weights(gt,maps,path,title):
    canvas=Image.new('RGB',(1380,1130),'white');d=ImageDraw.Draw(canvas)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',21);small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
    canvas.paste(ImageOps.contain(Image.fromarray(np.uint8(np.clip(gt[3]*255+.5,0,255))),(220,180)),(15,12))
    d.text((260,20),title,font=font,fill='black')
    d.text((260,62),'六组统一色标0～1；深色＝Real-ESRGAN占比更大。',font=font,fill='black')
    d.text((260,102),'0只用BasicVSR++；0.5两专家各半；1只用Real-ESRGAN。',font=small,fill='#444444')
    d.text((260,139),'展示片段中心帧；本版图块权重在七帧片段内保持不变。',font=small,fill='#444444')
    for i,(name,label) in enumerate(zip(METHODS,LABELS)):
        x=15+(i%3)*455;y=215+(i//3)*415;weight=maps[name][3]
        d.text((x,y),label,font=font,fill='black')
        d.text((x,y+30),f'平均 {weight.mean():.3f}；非零 {100*(weight>0).mean():.1f}%',font=small,fill='#555555')
        canvas.paste(ImageOps.contain(Image.fromarray(color(weight)),(440,350),Image.Resampling.NEAREST),(x,y+59))
    gradient=np.broadcast_to(color(np.linspace(0,1,640)[None]),(18,640,3)).copy();canvas.paste(Image.fromarray(gradient),(365,1062))
    for v in [0,.25,.5,.75,1]:d.text((360+int(v*640),1088),str(v),font=small,fill='black')
    canvas.save(path)


def main():
    OUT.mkdir(exist_ok=True);(OUT/'tables').mkdir(exist_ok=True);(OUT/'weights').mkdir(exist_ok=True)
    torch.set_num_threads(4);cv2.setNumThreads(2);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    training=json.loads((ROOT/'training.json').read_text())
    for name in ['lpips','temporal']:
        path=Path('checkpoints')/f'independent_{name}_router_v1.pt'
        assert hashlib.file_digest(path.open('rb'),'sha256').hexdigest()==training[name]['checkpoint_sha256']
    previous={}
    with (ROOT/'unseen_evaluation/rows.csv').open() as stream:
        for r in csv.DictReader(stream):previous[r['scene'],int(r['start']),r['mode'],r['method']]=r
    pp=load_basicvsr_pp('checkpoints/basicvsr_plusplus_reds4.pth',device);gan=load_realesrgan('checkpoints/RealESRGAN_x4plus.pth',device)
    evaluator=LPIPSEvaluator(device);rng=np.random.default_rng(20261221);rows=[];max_diff=0
    for scene in ['akiyo','bus']:
        source=Path('data/perceptual_router')/(scene+'_cif.y4m');frames=y4m_frames(source)
        for start in [0,70,140]:
            gt=np.stack(frames[start:start+7]);clean=np.stack([cv2.resize(image,(88,72),interpolation=cv2.INTER_CUBIC) for image in gt])
            for mode in ['clean','stress']:
                lr=clean if mode=='clean' else stress(clean,rng)
                s=infer_basicvsr_pp(pp,lr,device);g=infer_realesrgan(gan,lr,device,use_amp=False)
                cache=np.load(ROOT/'unseen_evaluation'/f'{scene}_{start}_{mode}_weights.npz')
                shape=cache['average'].shape
                maps={'basicvsr_pp':np.zeros(shape,np.float32),'uniform50':np.full(shape,.5,np.float32),'realesrgan':np.ones(shape,np.float32),
                      **{k:cache[k] for k in ['lpips','temporal','average']}}
                assert np.array_equal(maps['average'],(maps['lpips']+maps['temporal'])/2)
                current=[]
                for method in METHODS:
                    pred=s+maps[method][...,None]*(g-s)
                    values=evaluate_sequence(pred,gt,crop=4)
                    values.update(compute_lpips_metrics(pred[:,4:-4,4:-4],gt[:,4:-4,4:-4],device,batch_size=2,evaluator=evaluator))
                    row={'scene':scene,'start':start,'mode':mode,'method':method,'frames':7,'pairs':6,
                         **{k:values[k] for k in KEYS},'mean_weight':float(maps[method].mean()),'nonzero_fraction':float((maps[method]>0).mean())}
                    if method!='realesrgan':
                        ref=previous[scene,start,mode,method]
                        diff=max(abs(row[k]-float(ref[k])) for k in ['lpips','tlpips_error'])
                        max_diff=max(max_diff,diff);assert diff<1e-5
                    rows.append(row);current.append(row)
                title=f'{scene} 第{start}～{start+6}帧｜'+('正常输入' if mode=='clean' else '受损输入')
                render_table(current,OUT/'tables'/f'{scene}_{start}_{mode}.png',title)
                render_weights(gt,maps,OUT/'weights'/f'{scene}_{start}_{mode}.png',title)
                write_csv(OUT/'per_clip_metrics.csv',rows)
                print(scene,start,mode,'six-way report complete',flush=True)
    aggregate=[]
    for scene in ['all','akiyo','bus']:
        for mode in ['clean','stress']:
            group=[]
            for method in METHODS:
                subset=[r for r in rows if r['mode']==mode and r['method']==method and (scene=='all' or r['scene']==scene)]
                r={'scene':scene,'mode':mode,'method':method,'frames':sum(a['frames'] for a in subset),'pairs':sum(a['pairs'] for a in subset),
                   **{k:float(np.average([a[k] for a in subset],weights=[a['pairs'] if k=='tlpips_error' else a['frames'] for a in subset])) for k in KEYS},
                   'mean_weight':float(np.mean([a['mean_weight'] for a in subset]))}
                group.append(r);aggregate.append(r)
            render_table(group,OUT/f'{scene}_{mode}_table.png',('两场景汇总' if scene=='all' else scene)+'｜'+('正常输入' if mode=='clean' else '受损输入'))
    write_csv(OUT/'aggregate.csv',aggregate)
    (OUT/'verification.json').write_text(json.dumps({'complete':True,'methods':METHODS,'metrics':KEYS,'frames_total':84,
        'frames_per_condition':42,'pairs_per_condition':36,'clip_metric_rows':len(rows),'aggregate_rows':len(aggregate),
        'max_prior_metric_reproduction_difference':max_diff,'trained_again':False,
        'weight_figures':12,'clip_tables':12,'aggregate_tables':6,
        'baseline_expert':'BasicVSR++ (not original BasicVSR)','quality_accepted':False,'acceptance_decision_unchanged':True},indent=2))
    print('six-way report complete',flush=True)


if __name__=='__main__':main()

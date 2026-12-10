"""TecoGAN audit: only toggle clipping of the recurrent state; no retraining."""
import os
os.environ.setdefault('USE_TF','0');os.environ.setdefault('MPLCONFIGDIR','tmp/matplotlib')
import csv,json,hashlib
from pathlib import Path
import cv2,numpy as np,torch
from vsr_project.tecogan import load_tecogan,infer_tecogan
from vsr_project.io import read_rgb
from vsr_project.metrics import evaluate_sequence
from vsr_project.perceptual_metrics import LPIPSEvaluator,compute_lpips_metrics

OUT=Path('results/tecogan_implementation_audit')


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


@torch.inference_mode()
def infer_feedback(model,frames,device,clip_feedback,warmup_frames=5):
    warmup=min(max(warmup_frames,0),len(frames)-1)
    indices=list(range(warmup,0,-1))+list(range(len(frames)))
    # Match production's channels-last tensor strides too, so changing layout
    # cannot introduce a second numerical factor into the feedback comparison.
    x=torch.from_numpy(frames.transpose(0,3,1,2)).to(device)
    previous_lr=previous_sr=None;outputs=[];ranges=[]
    for position,index in enumerate(indices):
        current=x[index:index+1];raw=model.step(current,previous_lr,previous_sr)
        ranges.append({'step':position,'frame_index':index,'warmup':position<warmup,
            'min':float(raw.min()),'max':float(raw.max()),'outside_fraction':float(((raw<0)|(raw>1)).float().mean())})
        output=raw.clamp(0,1)
        if position>=warmup:outputs.append(output[0].permute(1,2,0).cpu().numpy())
        previous_lr=current;previous_sr=output if clip_feedback else raw
    return np.stack(outputs),ranges


def main():
    torch.set_num_threads(4);cv2.setNumThreads(2);device=torch.device('cuda');OUT.mkdir(exist_ok=True)
    if (OUT/'summary.json').exists():raise FileExistsError('Preserve completed check')
    checkpoint=Path('checkpoints/TecoGAN_official_x4.pth')
    assert sha(checkpoint)=='20f6b2bc20a20346907ba67b61fa1194c92e3870089d9c7aa3f0bf55f94c2e98'
    model=load_tecogan(checkpoint,device);evaluator=LPIPSEvaluator(device)
    previous=Path('results/realesrgan_implementation_audit/metrics.csv')
    with previous.open(encoding='utf-8-sig') as f:
        baseline={(r['scene'],r['method']):r for r in csv.DictReader(f)}
    (OUT/'protocol.json').write_text(json.dumps({'frames':[14,20],'scenes':['000','011','015','020'],'total_frames':28,'pairs':24,
        'precision':'FP32 RGB0..1, output clipped for metric, no PNG quantization','crop':4,'warmup':5,
        'single_change':'only raw versus clipped previous generated image feedback; both exported predictions clipped to0..1',
        'checkpoint_sha256':sha(checkpoint),'raw_checkpoint_zip_sha256':sha('tmp/tecogan_model.zip'),
        'baseline_source_sha256':sha(previous),'baselines':'PP cached and official-full Real from same28 frame audit',
        'official_source':'https://github.com/thunil/TecoGAN/blob/master/main.py#L182-L204',
        'limits':'PyTorch official-state-compatible variant, not full TF1 end-to-end execution; component parity checked separately',
        'training':False,'production_feedback':'raw state (corrected); clipped variant retained only as historical control','standard_input_only':True},indent=2))
    rows=[];ranges={};differences=[]
    keys=['psnr','ssim','lpips','tlpips_error','tlpips_pred','tlpips_gt']
    for scene in ['000','011','015','020']:
        names=[f'{i:08d}.png' for i in range(14,21)]
        low=np.stack([read_rgb(Path('data/REDS4/sharp_bicubic')/scene/f) for f in names])
        gt=np.stack([read_rgb(Path('data/REDS4/GT')/scene/f) for f in names])
        production=infer_tecogan(model,low,device,use_amp=False)
        current,clip_ranges=infer_feedback(model,low,device,True)
        official,state_ranges=infer_feedback(model,low,device,False)
        assert np.array_equal(production,official),'Production must use official raw-state feedback'
        assert np.isfinite(official).all()
        ranges[scene]={'project_clipped':clip_ranges,'official_raw':state_ranges}
        differences.append({'scene':scene,'mean_abs_output_change':float(np.mean(abs(current-official))),
            'max_abs_output_change':float(np.max(abs(current-official)))})
        for name,pred in [('project_clipped_state',current),('official_raw_state',official)]:
            values=evaluate_sequence(pred,gt,crop=4)
            values.update(compute_lpips_metrics(pred[:,4:-4,4:-4],gt[:,4:-4,4:-4],device,batch_size=2,evaluator=evaluator))
            rows.append({'scene':scene,'method':name,**{k:values[k] for k in keys}})
        for name in ['basicvsr_pp_cached','official_full']:
            old=baseline[scene,name]
            rows.append({'scene':scene,'method':('realesrgan_official_full_cached' if name=='official_full' else name),
                **{k:float(old[k]) if old.get(k) not in [None,''] else None for k in keys}})
        draw(scene,gt[3],current[3],official[3],[r for r in rows if r['scene']==scene])
        with (OUT/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        print('TecoGAN feedback audit',scene,flush=True)
    methods=['basicvsr_pp_cached','realesrgan_official_full_cached','project_clipped_state','official_raw_state']
    aggregate={m:{k:float(np.mean([r[k] for r in rows if r['method']==m])) for k in keys[:4]} for m in methods}
    (OUT/'state_ranges.json').write_text(json.dumps(ranges,indent=2))
    result={'metrics':aggregate,'output_differences':differences,'weights_unchanged':sha(checkpoint)=='20f6b2bc20a20346907ba67b61fa1194c92e3870089d9c7aa3f0bf55f94c2e98'}
    (OUT/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)


def draw(scene,gt,current,official,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.unicode_minus':False})
    fig,axes=plt.subplots(2,2,figsize=(13.5,10));fig.suptitle(f'TecoGAN反馈审计｜REDS4 {scene} 第14–20帧｜标准输入、FP32',fontsize=16)
    for i,(label,image) in enumerate([('GT第17帧',gt),('原版：裁剪反馈',current),('按官方：原值反馈',official)]):
        ax=fig.add_axes([.11+i*.29,.74,.25,.18]);ax.imshow(image);ax.axis('off');ax.set_title(label,fontsize=11)
    names=['basicvsr_pp_cached','realesrgan_official_full_cached','project_clipped_state','official_raw_state']
    labels=['BasicVSR++缓存','Real整帧缓存','Teco：原裁剪反馈','Teco：官方原值反馈']
    for ax,key,label in zip(axes.flat,['psnr','ssim','lpips','tlpips_error'],['PSNR ↑','SSIM ↑','LPIPS ↓','时间LPIPS误差 ↓']):
        values=[next(r for r in rows if r['method']==m)[key] for m in names]
        ax.barh(labels,values,color=['#899aaa','#a99c83','#ae8588','#719d90']);ax.invert_yaxis();ax.set_title(label);ax.set_xlim(0,max(values)*1.25)
        for j,v in enumerate(values):ax.text(v+max(values)*.02,j,f'{v:.5f}',va='center',fontsize=9)
    fig.subplots_adjust(top=.64,left=.21,right=.97,bottom=.10,wspace=.8,hspace=.5)
    fig.text(.04,.035,'只比较反馈裁剪这一项，权重/输入/5帧预热不变；输出均裁至0–1，×4 RGB、HR裁边4。\n两种Teco本轮推理；PP/Real复用同28帧指标。不是融合/新训练结果，也非全量评估。',fontsize=10)
    fig.savefig(OUT/f'{scene}_audit.png',dpi=150);plt.close(fig)


if __name__=='__main__':main()

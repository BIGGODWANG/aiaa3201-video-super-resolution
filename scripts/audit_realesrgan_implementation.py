"""No training: compare project tiling, full-frame inference and official RRDB forward."""
import os
os.environ.setdefault('USE_TF','0');os.environ.setdefault('MPLCONFIGDIR','tmp/matplotlib')
import csv,json,hashlib
from pathlib import Path
import cv2,numpy as np,torch
from torch import nn
from torch.nn import functional as F
from vsr_project.realesrgan import load_realesrgan,infer_realesrgan
from vsr_project.io import read_rgb
from vsr_project.metrics import evaluate_sequence
from vsr_project.perceptual_metrics import LPIPSEvaluator,compute_lpips_metrics

OUT=Path('results/realesrgan_implementation_audit')
SOURCE=Path('tmp/realesrgan_audit/official_rrdbnet_arch.py')


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def official_model(device):
    # Reviewed unmodified upstream forward code. Package-registration and random
    # initialization utilities are replaced only to avoid installing BasicSR;
    # strict EMA loading overwrites every learned tensor before inference.
    assert sha(SOURCE)=='6aa8eb3f77e918b90eeff4ebfaf8745abe0c40eb8fcc03abbc1928693d70ab58'
    source=SOURCE.read_text().replace('from basicsr.utils.registry import ARCH_REGISTRY','').replace('from .arch_util import default_init_weights, make_layer, pixel_unshuffle','')
    class Registry:
        def register(self):return lambda cls:cls
    namespace={'ARCH_REGISTRY':Registry(),'default_init_weights':lambda *a,**k:None,
        'make_layer':lambda block,n,**kwargs:nn.Sequential(*[block(**kwargs) for _ in range(n)]),
        'pixel_unshuffle':lambda x,scale:F.pixel_unshuffle(x,scale)}
    exec(compile(source,str(SOURCE),'exec'),namespace)
    model=namespace['RRDBNet'](num_in_ch=3,num_out_ch=3,scale=4,num_feat=64,num_block=23,num_grow_ch=32)
    payload=torch.load('checkpoints/RealESRGAN_x4plus.pth',map_location='cpu',weights_only=False)
    assert list(payload)==['params_ema']
    model.load_state_dict(payload['params_ema'],strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def reference_frames(model,frames,device):
    results=[]
    for frame in frames:
        x=torch.as_tensor(frame.transpose(2,0,1).copy(),device=device)[None]
        results.append(model(x).clamp(0,1)[0].permute(1,2,0).cpu().numpy())
    return np.stack(results)


def main():
    torch.set_num_threads(4);cv2.setNumThreads(2);device=torch.device('cuda');OUT.mkdir(exist_ok=True)
    if (OUT/'summary.json').exists():raise FileExistsError('Preserve completed implementation check')
    checkpoint=Path('checkpoints/RealESRGAN_x4plus.pth')
    assert sha(checkpoint)=='4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1'
    project=load_realesrgan(checkpoint,device);reference=official_model(device)
    lpips=LPIPSEvaluator(device);rows=[];parity=[];differences=[]
    with Path('results/direct_weight_reds_v1/reds4_check28/metrics.csv').open(encoding='utf-8-sig') as f:
        old={(r['scene'],r['method']):r for r in csv.DictReader(f)}
    with Path('results/direct_weight_reds_v1/protocol.json').open() as f:train_protocol=json.load(f)
    (OUT/'protocol.json').write_text(json.dumps({'sequences':['000','011','015','020'],'frames':[14,20],'frames_total':28,
        'scale':4,'crop':4,'precision':'float32, RGB0..1, no output PNG quantization for metrics',
        'weights_sha256':sha(checkpoint),'upstream_source_url':'https://raw.githubusercontent.com/XPixelGroup/BasicSR/master/basicsr/archs/rrdbnet_arch.py',
        'upstream_source_sha256':sha(SOURCE),'reference_dependencies':'registry stub, no-op initialization, make_layer; forward unmodified, strict full EMA tensor loading',
        'variants':['project default tile256 overlap16 averaged','official RRDB full-frame; CLI tile0/pre_pad0 equivalent'],
        'baseline':'BasicVSR++ prior same28 frames, not rerun; current project Real metrics checked against historical values',
        'training':False,'production_inference_changed':False,'prior_training_crops':'64x64, do not activate project tiling'},indent=2))
    # Small training-crop parity: this path never used project tiling.
    with np.load('results/dense_reds_v1/cache/train_001_0.npz') as d:small=d['low'][:1]
    a=infer_realesrgan(project,small,device,tile_size=0,use_amp=False);b=reference_frames(reference,small,device)
    parity.append({'sample':'training001_crop64','max_abs':float(np.max(abs(a-b))),'mean_abs':float(np.mean(abs(a-b)))})
    for scene in ['000','011','015','020']:
        names=[f'{i:08d}.png' for i in range(14,21)]
        low=np.stack([read_rgb(Path('data/REDS4/sharp_bicubic')/scene/f) for f in names])
        gt=np.stack([read_rgb(Path('data/REDS4/GT')/scene/f) for f in names])
        tiled=infer_realesrgan(project,low,device,use_amp=False)
        full=reference_frames(reference,low,device)
        sample_full=infer_realesrgan(project,low[:1],device,tile_size=0,use_amp=False)
        parity.append({'sample':scene+'_full320x180','max_abs':float(np.max(abs(full[:1]-sample_full))),
                       'mean_abs':float(np.mean(abs(full[:1]-sample_full)))})
        changes=np.mean(abs(tiled-full),axis=-1)
        differences.append({'scene':scene,'mean_abs_rgb':float(changes.mean()),'max_abs_rgb':float(np.max(abs(tiled-full)))})
        for method,pred in [('project_tiled',tiled),('official_full',full)]:
            values=evaluate_sequence(pred,gt,crop=4)
            values.update(compute_lpips_metrics(pred[:,4:-4,4:-4],gt[:,4:-4,4:-4],device,batch_size=2,evaluator=lpips))
            row={'scene':scene,'method':method,**{k:values[k] for k in ['psnr','ssim','lpips','tlpips_error','tlpips_pred','tlpips_gt']}}
            if method=='project_tiled':
                assert all(abs(row[k]-float(old[scene,'realesrgan'][k]))<1e-5 for k in ['psnr','ssim','lpips','tlpips_error'])
            rows.append(row)
        rows.append({'scene':scene,'method':'basicvsr_pp_cached',**{k:float(old[scene,'basicvsr_pp'][k]) for k in ['psnr','ssim','lpips','tlpips_error']},'tlpips_pred':None,'tlpips_gt':None})
        draw(scene,gt[3],tiled[3],full[3],[r for r in rows if r['scene']==scene])
        with (OUT/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        print('Real-ESRGAN implementation audit',scene,'parity',parity[-1],flush=True)
    aggregate={m:{k:float(np.mean([r[k] for r in rows if r['method']==m])) for k in ['psnr','ssim','lpips','tlpips_error']}
        for m in ['basicvsr_pp_cached','project_tiled','official_full']}
    result={'metrics':aggregate,'parity':parity,'tile_differences':differences,
        'source_checkpoint_unchanged':sha(checkpoint)==train_protocol['expert_sha256'][checkpoint.name],
        'notes':'full-reference is continuous RGB, matching project evaluation; official PNG export adds rounding but not a different neural output; no production code or old caches changed'}
    (OUT/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)


def draw(scene,gt,tiled,full,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.unicode_minus':False})
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    fig.suptitle(f'Real-ESRGAN实现审计｜REDS4 {scene} 第14–20帧｜非融合训练',fontsize=17)
    for i,(label,image) in enumerate([('GT第17帧',gt),('项目原分块推理',tiled),('官方结构整帧推理',full)]):
        ax=fig.add_axes([.10+i*.30,.73,.25,.19]);ax.imshow(image);ax.axis('off');ax.set_title(label,fontsize=11)
    methods=['basicvsr_pp_cached','project_tiled','official_full'];labels=['BasicVSR++（原缓存）','Real：项目分块','Real：官方整帧']
    for ax,key,label in zip(axes.flat,['psnr','ssim','lpips','tlpips_error'],['PSNR ↑','SSIM ↑','LPIPS ↓','时间LPIPS误差 ↓']):
        values=[next(r for r in rows if r['method']==m)[key] for m in methods]
        ax.barh(labels,values,color=['#889aaa','#bb9988','#699c8a']);ax.invert_yaxis();ax.set_title(label);ax.set_xlim(0,max(values)*1.25)
        for j,value in enumerate(values):ax.text(value+max(values)*.02,j,f'{value:.5f}',va='center',fontsize=10)
    fig.subplots_adjust(top=.63,left=.20,right=.97,bottom=.09,wspace=.8,hspace=.5)
    fig.text(.04,.025,'相同输入/GT，×4 RGB、裁边4、FP32。BasicVSR++复用原28帧指标；两种Real本轮计算。',fontsize=10)
    fig.savefig(OUT/f'{scene}_audit.png',dpi=150);plt.close(fig)


if __name__=='__main__':main()

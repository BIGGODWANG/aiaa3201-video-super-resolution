"""Initial controlled PP/TecoGAN disagreement experiment; standard REDS4 only."""
import os
os.environ.setdefault('USE_TF','0');os.environ.setdefault('MPLCONFIGDIR','tmp/matplotlib_vgg_disagreement')
import json,csv,hashlib,time
from pathlib import Path
import cv2,numpy as np,torch
from vsr_project.basicvsr_pp import load_basicvsr_pp,infer_basicvsr_pp
from vsr_project.tecogan import load_tecogan,infer_tecogan
from vsr_project.vgg_disagreement import VGGDisagreement
from vsr_project.io import read_rgb,write_rgb,write_video
from vsr_project.metrics import evaluate_sequence
from vsr_project.perceptual_metrics import LPIPSEvaluator,compute_lpips_metrics
OUT=Path('results/vgg_disagreement_v1');CK={'basicvsr_pp':Path('checkpoints/basicvsr_plusplus_reds4.pth'),'tecogan':Path('checkpoints/TecoGAN_official_x4.pth'),'vgg':Path('checkpoints/vgg_disagreement/vgg16_relu3_3.pth')}
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2),encoding='utf-8')
def csvwrite(rows):
    with (OUT/'metrics.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def draw(scene,gt,stable,teco,fused,d,w,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,4,figsize=(17,8));fig.suptitle(f'VGG disagreement | REDS4 {scene} | metrics: frames 14-20, 7 paired GT targets',fontsize=15)
    methods=['basicvsr_pp','fixed_half','tecogan','vgg_disagreement'];labels=['PP','Fixed 0.5','TecoGAN','VGG blend']
    for ax,key,title in zip(axes,['psnr','ssim','lpips','tlpips_error'],['PSNR (higher)','SSIM (higher)','LPIPS (lower)','Temporal LPIPS error (lower)']):
        values=[next(r for r in rows if r['method']==m)[key] for m in methods]
        ax.barh(labels,values,color=['#7297ab','#b2b8bc','#d4a06d','#799e81']);ax.invert_yaxis();ax.set_xlim(0,max(values)*1.3);ax.set_title(title)
        for j,v in enumerate(values):ax.text(v+max(values)*.015,j,f'{v:.5f}',va='center',fontsize=8)
    fig.subplots_adjust(top=.86,bottom=.55,left=.07,right=.98,wspace=.8)
    tiles=[('GT',gt[3]),('BasicVSR++',stable[3]),('TecoGAN',teco[3]),('VGG blend',fused[3]),('VGG distance',d[3]),('TecoGAN weight',w[3])]
    for i,(title,im) in enumerate(tiles):
        ax=fig.add_axes([.015+i*.164,.17,.153,.28]);ax.set_title(title+' | frame 17',fontsize=10);ax.axis('off')
        if i<4:ax.imshow(np.clip(im,0,1))
        else:
            h=ax.imshow(im,cmap='viridis',vmin=0,vmax=1)
    fig.colorbar(h,cax=fig.add_axes([.68,.115,.29,.015]),orientation='horizontal',label='Distance / weight, shared 0-1 scale')
    fig.text(.025,.045,'Same standard LR, frozen published PP/TecoGAN; FP32; RGB x4; HR metric crop 4.\nFrozen ImageNet VGG16 relu3_3; per-frame normalized-feature distance; alpha = D/(D+0.1), fixed before evaluation.\nWeights use no GT, no trained router, semantic protection or temporal smoothing. Distance and alpha both use 0-1 scales.\nThese are 28-frame feasibility checks, not full REDS4 results. Model disagreement is not calibrated uncertainty or proof that TecoGAN is correct.',fontsize=10)
    fig.savefig(OUT/(scene+'_combined.png'),dpi=140);plt.close(fig)
def main():
    torch.set_num_threads(4);cv2.setNumThreads(2);OUT.mkdir(exist_ok=True)
    if (OUT/'protocol.json').exists():raise FileExistsError('Preserve existing experiment')
    protocol={'complete':False,'scenes':['000','011','015','020'],'frames':[14,20],'targets':28,'temporal_pairs':24,'experts':'BasicVSR++ and official-converted TecoGAN raw feedback; same LR input','weights_sha256':{k:sha(v) for k,v in CK.items()},'precision':'FP32 for both experts and VGG','layer':'VGG16 relu3_3','feature_distance':'0.5 sum over channels of squared difference between L2-normalized feature vectors; zero-safe cosine equivalent','distance_upsample':'bilinear to HR, align_corners=False','weight':'D/(D+0.1), fixed without GT tuning','interpretation':'model disagreement heuristic, not calibrated probability or an optimal mixing label','controls':['PP alone','fixed half','TecoGAN alone','VGG disagreement'],'scope_note':'New PP/Teco pair: old learned LPIPS/time routers trained for a different expert pair are not valid controls and are not reused','training':False,'standard_input_only':True,'protected_regions':'No guaranteed face/text preservation in this first isolated scheme','metrics':'same RGB outputs, no PNG round trip; crop4; AlexNet LPIPS; temporal adjacent LPIPS distance mismatch'}
    dump(OUT/'protocol.json',protocol);device=torch.device('cuda')
    pp=load_basicvsr_pp(CK['basicvsr_pp'],device).requires_grad_(False);teco=load_tecogan(CK['tecogan'],device).requires_grad_(False)
    router=VGGDisagreement.from_checkpoint(CK['vgg'],device);evaluator=LPIPSEvaluator(device);rows=[];stats=[]
    for scene in protocol['scenes']:
        low=np.stack([read_rgb(Path('data/REDS4/sharp_bicubic')/scene/f'{i:08d}.png') for i in range(14,21)])
        gt=np.stack([read_rgb(Path('data/REDS4/GT')/scene/f'{i:08d}.png') for i in range(14,21)])
        stable=infer_basicvsr_pp(pp,low,device,use_amp=False);generative=infer_tecogan(teco,low,device,use_amp=False)
        fused=[];distance=[];weights=[]
        for a,b in zip(stable,generative):
            x=torch.from_numpy(a.transpose(2,0,1))[None].to(device);y=torch.from_numpy(b.transpose(2,0,1))[None].to(device)
            f,m=router(x,y);fused.append(f[0].permute(1,2,0).cpu().numpy());distance.append(m['distance'][0,0].cpu().numpy());weights.append(m['tecogan_weight'][0,0].cpu().numpy())
        fused=np.stack(fused);d=np.stack(distance);w=np.stack(weights)
        assert np.isfinite(fused).all() and np.isfinite(d).all() and np.isfinite(w).all()
        dest=OUT/scene;dest.mkdir(exist_ok=True);np.savez_compressed(dest/'maps.npz',distance=d,tecogan_weight=w)
        methods={'basicvsr_pp':stable,'fixed_half':(stable+generative)/2,'tecogan':generative,'vgg_disagreement':fused}
        for name,pred in methods.items():
            values=evaluate_sequence(pred,gt,crop=4);values.update(compute_lpips_metrics(pred[:,4:-4,4:-4],gt[:,4:-4,4:-4],device,batch_size=2,evaluator=evaluator))
            rows.append({'scene':scene,'method':name,**values});write_video(dest/(name+'.mp4'),pred,fps=24);write_rgb(dest/(name+'_17.png'),pred[3])
        write_video(dest/'tecogan_weight.mp4',np.repeat(w[...,None],3,axis=-1),fps=24);write_rgb(dest/'GT_17.png',gt[3]);csvwrite(rows)
        # GT used only to diagnose error after routing, never to set alpha.
        stats.append({'scene':scene,'distance_mean':float(d.mean()),'weight_mean':float(w.mean()),'weight_std':float(w.std()),'weight_quantiles':np.quantile(w,[0,.1,.5,.9,1]).tolist(),'fraction_favoring_TecoGAN':float((w>.5).mean())})
        draw(scene,gt,stable,generative,fused,d,w,[r for r in rows if r['scene']==scene]);print(scene,'complete',flush=True)
    keys=['psnr','ssim','lpips','tlpips_error'];agg={m:{k:float(np.mean([r[k] for r in rows if r['method']==m])) for k in keys} for m in methods}
    assert len(rows)==16 and all(np.isfinite(r[k]) for r in rows for k in keys)
    protocol['complete']=True;dump(OUT/'summary.json',{'aggregate_28_frames':agg,'weight_statistics':stats});dump(OUT/'protocol.json',protocol)
    print(json.dumps(agg,indent=2),flush=True)
if __name__=='__main__':main()

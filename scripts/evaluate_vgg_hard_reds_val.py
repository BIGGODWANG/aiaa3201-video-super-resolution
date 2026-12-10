"""VGG disagreement hard routing, with separate semantic-constraint control."""
import os
os.environ.setdefault('USE_TF','0');os.environ.setdefault('MPLCONFIGDIR','tmp/matplotlib_vgg_hard')
import json,csv,hashlib
from pathlib import Path
import cv2,numpy as np,torch
from vsr_project.basicvsr_pp import load_basicvsr_pp,infer_basicvsr_pp
from vsr_project.tecogan import load_tecogan,infer_tecogan
from vsr_project.vgg_disagreement import VGGDisagreement,hard_route
from vsr_project.semantic_regions import SemanticRegions
from vsr_project.io import read_rgb,write_rgb,write_video
from vsr_project.metrics import evaluate_sequence
from vsr_project.perceptual_metrics import LPIPSEvaluator,compute_lpips_metrics
OUT=Path('results/vgg_hard_reds_val_v2')
DATA=Path('data/reds_val_part12')
CURRENT_START=0
CK={'basicvsr_pp':Path('checkpoints/basicvsr_plusplus_reds4.pth'),'tecogan':Path('checkpoints/TecoGAN_official_x4.pth'),'vgg':Path('checkpoints/vgg_disagreement/vgg16_relu3_3.pth')}
METHODS=['basicvsr_pp','tecogan','vgg_hard','vgg_hard_semantic']
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2),encoding='utf-8')
def draw(scene,gt,pp,teco,hard,semantic,d,raw_mask,mask,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels=['PP','TecoGAN','Hard','Hard+semantic']
    fig,axes=plt.subplots(1,4,figsize=(18,9));fig.suptitle(f'VGG HARD selection | REDS validation {scene} | metrics: frames {CURRENT_START}-{CURRENT_START+6}, 7 corresponding GT targets',fontsize=15)
    for ax,key,title in zip(axes,['psnr','ssim','lpips','tlpips_error'],['PSNR (higher)','SSIM (higher)','LPIPS (lower)','Temporal LPIPS error (lower)']):
        v=[next(r[key] for r in rows if r['method']==m) for m in METHODS]
        ax.barh(labels,v,color=['#7297ab','#d4a06d','#8cafaa','#849d66']);ax.invert_yaxis();ax.set_xlim(0,max(v)*1.3);ax.set_title(title)
        for i,x in enumerate(v):ax.text(x+max(v)*.015,i,f'{x:.5f}',va='center',fontsize=8)
    fig.subplots_adjust(top=.86,bottom=.58,left=.08,right=.98,wspace=.85)
    imgs=[('GT',gt[3]),('BasicVSR++',pp[3]),('TecoGAN',teco[3]),('Hard selection',hard[3]),('Hard + semantic',semantic[3]),('Uncertainty D',d[3]),('TecoGAN selected',mask[3])]
    for i,(title,x) in enumerate(imgs):
        ax=fig.add_axes([.012+i*.141,.136,.133,.30]);ax.set_title(title+f' | {CURRENT_START+3}',fontsize=9);ax.axis('off')
        if i<5:ax.imshow(x)
        elif i==5:
            im=ax.imshow(x,cmap='viridis',vmin=0,vmax=1)
            fig.colorbar(im,cax=fig.add_axes([.72,.115,.12,.012]),orientation='horizontal')
        else:ax.imshow(x,cmap='gray',vmin=0,vmax=1)
    fig.text(.025,.035,f'Metrics: 7 frames per video; images/maps: frame {CURRENT_START+3}. Standard LR x4 RGB, HR crop4.\nFrozen VGG16 relu3_3 normalized feature distance, fixed threshold D>0.1. No GT in routing; no linear output blend or boundary feathering.\nHard+semantic selects TecoGAN only in eligible texture outside detected text/face/person protection; all other pixels copy PP exactly.\nUncertainty is a model-disagreement proxy, not calibrated error probability. White selector = TecoGAN, black = BasicVSR++; D uses a fixed 0-1 color scale.',fontsize=9)
    fig.savefig(OUT/(scene+'_combined.png'),dpi=145);plt.close(fig)
    fig,axes=plt.subplots(1,4,figsize=(16,4.5));fig.suptitle(f'Pixel-wise disagreement and binary selection | REDS validation {scene}, frame {CURRENT_START+3}')
    axes[0].imshow(pp[3]);axes[0].set_title('BasicVSR++ reference view')
    im=axes[1].imshow(d[3],cmap='viridis',vmin=0,vmax=1);axes[1].set_title('Uncertainty D (fixed 0-1)')
    fig.colorbar(im,ax=axes[1],orientation='horizontal',fraction=.09,pad=.03)
    axes[2].imshow(raw_mask[3],cmap='gray',vmin=0,vmax=1);axes[2].set_title('D>0.1: raw selection')
    axes[3].imshow(mask[3],cmap='gray',vmin=0,vmax=1);axes[3].set_title('After semantic protection')
    for ax in axes:ax.axis('off')
    fig.text(.1,.035,'Binary selector: white = copy TecoGAN, black = copy BasicVSR++. RGB channels at each pixel always come from one expert.',fontsize=10)
    fig.subplots_adjust(top=.84,bottom=.16,left=.02,right=.98,wspace=.06)
    fig.savefig(OUT/(scene+'_uncertainty.png'),dpi=150);plt.close(fig)
def main():
    global CURRENT_START
    torch.set_num_threads(4);cv2.setNumThreads(2);OUT.mkdir(exist_ok=True)
    if (OUT/'protocol.json').exists():raise FileExistsError('Preserve prior results')
    protocol={'complete':False,'scenes':['000','011','015','020'],'frames':[14,20],'targets':28,'pairs':24,'threshold':.1,'tie':'PP','selection':'D>0.1 -> TecoGAN; otherwise PP; torch.where exact RGB copy, no output averaging','semantic_variant':'same raw selector AND texture probability>0.5 AND NOT protected text/face/person; no continuous eligible weighting','semantic_input':'PP output only, no GT','semantic_models':'existing SegFormer B0, PPOCRv3 DB text, YuNet face detector, existing thresholds and dilation','source':'VGG16 ImageNet relu3_3 normalized channel feature distance; bilinear HR distance before binary threshold','precision':'FP32 for both experts and VGG','weights_sha256':{k:sha(v) for k,v in CK.items()},'methods':METHODS,'standard_input_only':True,'training':False,'previous_version':'results/vgg_disagreement_v1','scope':'single factor soft-to-hard comparison on same inputs; semantic restriction is an explicitly separate variant','GT_role':'evaluation only','limits':'Disagreement is not calibrated uncertainty. Detected protection does not prove detector recall. No temporal smoothing; hard switches may add seams or flicker.'}
    data_protocol=json.loads((DATA/'protocol.json').read_text())
    input_manifest=json.loads((DATA/'manifest.json').read_text());assert input_manifest['complete']
    for record in input_manifest['records']:assert sha(Path(record['file']))==record['sha256']
    old=json.loads(Path('results/vgg_hard_route_v2/protocol.json').read_text())
    assert protocol['weights_sha256']==old['weights_sha256'] and protocol['threshold']==old['threshold']
    protocol.update(scenes=data_protocol['validation'],frame_ranges={k:[v,v+6] for k,v in data_protocol['starts'].items()},targets=210,pairs=180,source_split='official REDS validation',scope='30 validation sequences x 7 frames, same fixed VGG hard router and semantic rules as REDS4 v2; no new tuning',pretraining_caveat='Published experts may have seen REDS validation during original pretraining; not asserted to be unseen to pretraining.',input_manifest_sha256=sha(DATA/'manifest.json'),semantic_weights_sha256={str(p):sha(p) for p in [Path('checkpoints/segformer_b0/model.safetensors'),Path('checkpoints/text_detection_ppocrv3.onnx'),Path('checkpoints/face_detection_yunet.onnx')]},completed_scenes=[])
    protocol.pop('frames',None)
    assert len(protocol['scenes'])==30
    dump(OUT/'protocol.json',protocol)
    device=torch.device('cuda');ppmodel=load_basicvsr_pp(CK['basicvsr_pp'],device).requires_grad_(False);tecomodel=load_tecogan(CK['tecogan'],device).requires_grad_(False)
    router=VGGDisagreement.from_checkpoint(CK['vgg'],device);regions=SemanticRegions(device);evaluator=LPIPSEvaluator(device);rows=[];stats=[];checks=[]
    for scene in protocol['scenes']:
        CURRENT_START=data_protocol['starts'][scene]
        lr=np.stack([read_rgb(DATA/'LR'/scene/f'{i:08d}.png') for i in range(CURRENT_START,CURRENT_START+7)])
        gt=np.stack([read_rgb(DATA/'GT'/scene/f'{i:08d}.png') for i in range(CURRENT_START,CURRENT_START+7)])
        pp=infer_basicvsr_pp(ppmodel,lr,device,use_amp=False);teco=infer_tecogan(tecomodel,lr,device,use_amp=False)
        raw=[];constrained=[];distances=[];raw_masks=[];masks=[];protected=[];eligible=[]
        for a,b in zip(pp,teco):
            x=torch.from_numpy(a.transpose(2,0,1))[None].to(device);y=torch.from_numpy(b.transpose(2,0,1))[None].to(device)
            d=router.distance(x,y);sem=regions(a)
            allowed=torch.from_numpy(sem['eligible']>0)[None,None].to(device);protect=torch.from_numpy(sem['protected']>0)[None,None].to(device)
            h,m=hard_route(x,y,d);hs,ms=hard_route(x,y,d,eligible=allowed,protected=protect)
            assert torch.equal(h,torch.where(m,y,x)) and torch.equal(hs,torch.where(ms,y,x))
            assert not (ms & protect).any()
            raw.append(h[0].permute(1,2,0).cpu().numpy());constrained.append(hs[0].permute(1,2,0).cpu().numpy())
            distances.append(d[0,0].cpu().numpy());raw_masks.append(m[0,0].cpu().numpy());masks.append(ms[0,0].cpu().numpy());protected.append(sem['protected']>0);eligible.append(sem['eligible']>0)
        raw,constrained,d,rm,mask,prot,elig=map(np.stack,[raw,constrained,distances,raw_masks,masks,protected,eligible])
        assert np.isfinite(d).all() and np.array_equal(rm,d>.1)
        assert np.array_equal(mask,rm & elig & ~prot)
        dest=OUT/scene;dest.mkdir(exist_ok=True);np.savez_compressed(dest/'maps.npz',uncertainty=d,raw_tecogan_selector=rm,semantic_tecogan_selector=mask,protected=prot,eligible=elig)
        methods={'basicvsr_pp':pp,'tecogan':teco,'vgg_hard':raw,'vgg_hard_semantic':constrained}
        for name,pred in methods.items():
            vals=evaluate_sequence(pred,gt,crop=4);vals.update(compute_lpips_metrics(pred[:,4:-4,4:-4],gt[:,4:-4,4:-4],device,batch_size=2,evaluator=evaluator));rows.append({'scene':scene,'source_split':'official_validation','start_frame':CURRENT_START,'end_frame':CURRENT_START+6,'method':name,**vals})
            write_video(dest/(name+'.mp4'),pred,fps=24);write_rgb(dest/(name+f'_{CURRENT_START+3:08d}.png'),pred[3])
        write_rgb(dest/'GT_center.png',gt[3])
        write_video(dest/'selector.mp4',np.repeat(mask[...,None],3,-1).astype(np.float32),fps=24)
        for i,frame in enumerate(range(CURRENT_START,CURRENT_START+7)):
            color=cv2.applyColorMap(np.uint8(np.clip(d[i],0,1)*255+.5),cv2.COLORMAP_VIRIDIS)
            cv2.imwrite(str(dest/f'uncertainty_{frame:08d}.png'),color);cv2.imwrite(str(dest/f'selector_{frame:08d}.png'),mask[i].astype(np.uint8)*255)
        assert np.array_equal(constrained[prot],pp[prot])
        stats.append({'scene':scene,'raw_TecoGAN_fraction':float(rm.mean()),'semantic_TecoGAN_fraction':float(mask.mean()),'protected_fraction':float(prot.mean()),'eligible_fraction':float(elig.mean()),'start_frame':CURRENT_START,'end_frame':CURRENT_START+6,'protected_max_abs_error':0.,'all_pixels_exact_expert_copies':True})
        with (OUT/'metrics.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        draw(scene,gt,pp,teco,raw,constrained,d,rm,mask,[r for r in rows if r['scene']==scene]);print(scene,'complete',flush=True)
        protocol['completed_scenes'].append(scene);dump(OUT/'protocol.json',protocol)
        for p in dest.glob('*.mp4'):
            cap=cv2.VideoCapture(str(p));n=0
            while cap.read()[0]:n+=1
            cap.release();assert n==7;checks.append({'file':str(p),'frames':n})
    keys=['psnr','ssim','lpips','tlpips_error'];aggregate={m:{k:float(np.mean([r[k] for r in rows if r['method']==m])) for k in keys} for m in METHODS}
    assert len(rows)==120 and all(np.isfinite(r[k]) for r in rows for k in keys)
    gains={}
    for method in METHODS[1:]:
        gains[method]={}
        for k in keys:
            values=[]
            for scene in protocol['scenes']:
                base=next(r[k] for r in rows if r['scene']==scene and r['method']=='basicvsr_pp')
                trial=next(r[k] for r in rows if r['scene']==scene and r['method']==method)
                values.append((trial-base) if k in ['psnr','ssim'] else (base-trial))
            gains[method][k]={'improved_sequences':sum(v>0 for v in values),'equal_sequences':sum(v==0 for v in values),'worse_sequences':sum(v<0 for v in values),'mean_oriented_gain':float(np.mean(values))}
    dump(OUT/'improvement_counts.json',gains)
    dump(OUT/'summary.json',{'aggregate_210_frames':aggregate,'selection_statistics':stats});dump(OUT/'verification.json',{'exact_expert_copy_all_pixels':True,'all_protected_pixels_equal_PP':True,'fixed_v2_configuration':True,'videos':checks});protocol['complete']=True;dump(OUT/'protocol.json',protocol);print(json.dumps(aggregate,indent=2),flush=True)
if __name__=='__main__':
    try:main()
    except Exception as e:
        import traceback
        OUT.mkdir(exist_ok=True);dump(OUT/'error.json',{'error':str(e),'traceback':traceback.format_exc()});raise

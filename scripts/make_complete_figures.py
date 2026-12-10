"""Create auditable, corresponding crops and explicit failure cases for frozen v2.

Core crops are fixed in advance; metric-selected failures are explicitly labeled.
Images use lossless 8-bit previews; reported scores use the original float outputs.
Protection invariants come from raw evaluator checks, not displayed MP4/PNG pixels.
"""
import argparse,json,os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path('tmp/matplotlib_344').resolve()))
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
from merge_complete_heldout import read_csv

NAMES={'gt':'GT','old_hybrid':'Old hybrid','basicvsr_pp':'BasicVSR++','realesrgan':'Real-ESRGAN','full_system':'Full system'}


def load(path):
    with np.load(path) as values:return {key:values[key] for key in values.files}


def save(fig,out,name):
    fig.savefig(out/f'{name}.pdf',dpi=300,bbox_inches='tight',pad_inches=.035)
    fig.savefig(out/f'{name}.png',dpi=220,bbox_inches='tight',pad_inches=.035)
    plt.close(fig)


def image_axis(ax,image,title=None):
    ax.imshow(image);ax.set_xticks([]);ax.set_yticks([])
    for spine in ax.spines.values():spine.set_visible(False)
    if title:ax.set_title(title,fontsize=8)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('results/part3_complete/reds4_heldout344_v2'))
    parser.add_argument('--extension',type=Path,default=Path('results/part3_complete/reds4_extension_v2'))
    parser.add_argument('--output',type=Path,default=Path('results/part3_complete/visuals344'))
    parser.add_argument('--preview-clean',action='store_true',help='Preview only fixed clean crops/maps before aggregate completion')
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    if not args.preview_clean:assert json.loads((args.root/'protocol.json').read_text())['complete']
    plt.rcParams.update({'font.size':8,'pdf.fonttype':42})
    rows=[] if args.preview_clean else read_csv(args.root/'rows.csv')
    aggregate=[] if args.preview_clean else read_csv(args.root/'aggregate.csv')
    center_root=args.extension/'centers'
    # Fixed crops: car structure, people/clothing, and central texture in remaining scenes.
    coordinates={'000':(220,340),'011':(60,120),'015':(480,240),'020':(480,240)}
    selections=[]
    for sequences,name in [(['000','011'],'core_comparison'),(['000','011','015','020'],'core_all_scenes')]:
        fig,axes=plt.subplots(len(sequences),5,figsize=(7.0,len(sequences)*.94),squeeze=False)
        for r,seq in enumerate(sequences):
            path=center_root/'clean'/seq/'00000031.npz';z=load(path);x,y=coordinates[seq]
            for c,key in enumerate(NAMES):image_axis(axes[r,c],z[key][y:y+180,x:x+320],NAMES[key] if r==0 else None)
            axes[r,0].set_ylabel(f'{seq}/31',fontsize=8)
            if name=='core_comparison':selections.append({'figure':name,'mode':'clean','sequence':seq,'frame':31,'crop_xywh':[x,y,320,180],'selection':'fixed before aggregate results'})
        fig.subplots_adjust(wspace=.025,hspace=.06)
        save(fig,out,name)
    # Two types of protected structure; identical absolute weight/probability scales.
    fig,axes=plt.subplots(2,3,figsize=(7,3.05))
    for r,(seq,frame) in enumerate([('011',31),('000',80)]):
        z=load(center_root/'clean'/seq/f'{frame:08d}.npz')
        overlay=z['basicvsr_pp'].copy();mask=z['protected']>.5
        overlay[mask]=np.uint8(.45*overlay[mask]+.55*np.array([255,40,40]))
        image_axis(axes[r,0],overlay,f'{seq}/{frame}: detected protection')
        im=axes[r,1].imshow(z['weight'].astype(np.float32),vmin=0,vmax=.25,cmap='magma')
        axes[r,1].set_title('Actual GAN weight (0--0.25)',fontsize=8);axes[r,1].set_axis_off()
        fig.colorbar(im,ax=axes[r,1],fraction=.03,pad=.015)
        im=axes[r,2].imshow(z['probability'].astype(np.float32),vmin=0,vmax=1,cmap='viridis')
        axes[r,2].set_title('Estimated benefit probability',fontsize=8);axes[r,2].set_axis_off()
        fig.colorbar(im,ax=axes[r,2],fraction=.03,pad=.015)
        selections.append({'figure':'protection_weights','mode':'clean','sequence':seq,'frame':frame,
                           'selection':'fixed person/text examples; detector masks are not annotations',
                           'weight_max':float(z['weight'].max()),'weight_mean':float(z['weight'].astype(np.float32).mean())})
    fig.subplots_adjust(wspace=.15,hspace=.22);save(fig,out,'protection_weights')
    fig,axes=plt.subplots(1,3,figsize=(7,1.55))
    for ax,(seq,frame,title) in zip(axes[:2],[('011',31,'011/31: person/face protection'),('000',80,'000/80: detected text/person')]):
        z=load(center_root/'clean'/seq/f'{frame:08d}.npz');overlay=z['basicvsr_pp'].copy();mask=z['protected']>.5
        overlay[mask]=np.uint8(.45*overlay[mask]+.55*np.array([255,40,40]));image_axis(ax,overlay,title)
    z=load(center_root/'clean'/'000'/'00000031.npz')
    im=axes[2].imshow(z['weight'].astype(np.float32),vmin=0,vmax=.25,cmap='magma')
    axes[2].set_title('000/31: actual GAN weight');axes[2].set_axis_off();fig.colorbar(im,ax=axes[2],fraction=.035,pad=.015)
    fig.subplots_adjust(wspace=.07);save(fig,out,'protection_weights_compact')
    fig,axes=plt.subplots(1,2,figsize=(3.4,1.05))
    z=load(center_root/'clean'/'011'/'00000031.npz');overlay=z['basicvsr_pp'].copy();mask=z['protected']>.5
    overlay[mask]=np.uint8(.45*overlay[mask]+.55*np.array([255,40,40]))
    image_axis(axes[0],overlay,'011/31: protection');axes[0].title.set_fontsize(6.5)
    z=load(center_root/'clean'/'000'/'00000031.npz')
    im=axes[1].imshow(z['weight'].astype(np.float32),vmin=0,vmax=.25,cmap='magma');axes[1].set_axis_off();axes[1].set_title('000/31: GAN weight',fontsize=6.5)
    bar=fig.colorbar(im,ax=axes[1],fraction=.035,pad=.015);bar.ax.tick_params(labelsize=5)
    fig.subplots_adjust(wspace=.06);save(fig,out,'protection_weights_column')
    # Additional risk maps keep their original MSE units, with a declared display ceiling.
    z=load(center_root/'clean'/'000'/'00000031.npz');fig,axes=plt.subplots(1,3,figsize=(7.2,1.7),constrained_layout=True)
    for ax,key,title in zip(axes,['stable_risk','generative_risk','probability'],['Predicted stable MSE','Predicted generative MSE','Benefit probability']):
        im=ax.imshow(z[key].astype(np.float32),vmin=0,vmax=1 if key=='probability' else .01,cmap='magma')
        ax.set_title(title,fontsize=7.5);ax.set_axis_off();bar=fig.colorbar(im,ax=ax,fraction=.035,pad=.025)
        bar.ax.tick_params(labelsize=6)
    save(fig,out,'risk_estimates')
    if args.preview_clean:
        print('Fixed clean visual previews only; no aggregate or failure claims made.');return
    # Both negative examples are identified from all newly evaluated blocks, not a hand-picked winning crop.
    candidates=[]
    for r in rows:
        if r['method']!='full_system' or int(r['start_frame'])<28:continue
        base=next(b for b in rows if b['method']=='basicvsr_pp' and (b['mode'],b['sequence'],b['start_frame'])==(r['mode'],r['sequence'],r['start_frame']))
        candidates.append((r,float(r['lpips'])-float(base['lpips'])))
    clean=max((x for x in candidates if x[0]['mode']=='clean'),key=lambda x:x[1])
    stressed=max((x for x in candidates if x[0]['mode']=='stress'),key=lambda x:float(x[0]['lpips']))
    fig,axes=plt.subplots(2,4,figsize=(7,2.1))
    for row,(record,delta) in enumerate([clean,stressed]):
        start=int(record['start_frame']);frame=start+min(3,int(float(record['frames']))-1);seq=record['sequence'];mode=record['mode']
        z=load(center_root/mode/seq/f'{frame:08d}.npz');x,y=coordinates[seq]
        for c,key in enumerate(['gt','basicvsr_pp','realesrgan','full_system']):image_axis(axes[row,c],z[key][y:y+180,x:x+320],NAMES[key] if row==0 else None)
        axes[row,0].set_ylabel(f'{mode}\n{seq}/{frame}',fontsize=8)
        selections.append({'figure':'failure_paired','mode':mode,'sequence':seq,'frame':frame,'crop_xywh':[x,y,320,180],
                           'selection':'largest clean full-minus-backbone block LPIPS' if mode=='clean' else 'largest stress full-system block LPIPS',
                           'block_lpips_delta_vs_backbone':delta,'block_lpips_full':float(record['lpips'])})
    fig.subplots_adjust(wspace=.025,hspace=.08);save(fig,out,'failure_paired')
    record,delta=stressed;start=int(record['start_frame']);frame=start+min(3,int(float(record['frames']))-1);seq=record['sequence']
    z=load(center_root/'stress'/seq/f'{frame:08d}.npz');x,y=coordinates[seq]
    fig,axes=plt.subplots(1,4,figsize=(7,1.2))
    for ax,key in zip(axes,['gt','basicvsr_pp','realesrgan','full_system']):image_axis(ax,z[key][y:y+180,x:x+320],NAMES[key])
    fig.subplots_adjust(wspace=.025);save(fig,out,'failure_stress')
    # A visually confirmed wheel-face false positive; never describe masks as perfect semantics.
    z=load(center_root/'clean'/'000'/'00000059.npz');face=z['face']>.5
    n,labels,stats,centroids=cv2.connectedComponentsWithStats(face.astype(np.uint8))
    wheel_candidates=[i for i in range(1,n) if centroids[i,0]<400]
    assert wheel_candidates,'Previously observed wheel-face false positive was not found'
    component=max(wheel_candidates,key=lambda i:stats[i,cv2.CC_STAT_AREA]);cx,cy=centroids[component]
    x=int(np.clip(cx-120,0,1040));y=int(np.clip(cy-75,0,570))
    fig,axes=plt.subplots(1,3,figsize=(5.6,1.5))
    image_axis(axes[0],z['gt'][y:y+150,x:x+240],'GT: vehicle wheel')
    overlay=z['basicvsr_pp'].copy();overlay[face]=np.uint8(.4*overlay[face]+.6*np.array([255,0,0]))
    image_axis(axes[1],overlay[y:y+150,x:x+240],'Face-mask false positive')
    image_axis(axes[2],z['full_system'][y:y+150,x:x+240],'Fused output')
    fig.subplots_adjust(wspace=.04);save(fig,out,'failure_detector')
    selections.append({'figure':'failure_detector','mode':'clean','sequence':'000','frame':59,'crop_xywh':[x,y,240,150],
                       'selection':'visually confirmed face-mask false positive on vehicle wheel'})
    # Unpaired phone evidence: original camera observation is explicitly not GT.
    folder=Path('results/phone_full/phone02');fig,axes=plt.subplots(1,5,figsize=(7,1.08))
    for ax,name,title in zip(axes,['original_observation','bicubic','basicvsr_pp','realesrgan','full_system'],
                            ['Observation (not GT)','Bicubic','BasicVSR++','Real-ESRGAN','Full system']):
        bgr=cv2.imread(str(folder/f'center_{name}.png'));assert bgr is not None
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);image_axis(ax,rgb[180:360,430:750],title)
    fig.subplots_adjust(wspace=.025);save(fig,out,'failure_phone')
    # Reliability is pooled only on the 288 new frames with stored sufficient statistics.
    bins=read_csv(args.root/'calibration_bins_extension.csv');fig,axes=plt.subplots(1,2,figsize=(6.3,2.5))
    for ax,mode in zip(axes,['clean','stress']):
        subset=[b for b in bins if b['mode']==mode and int(b['count'])>0]
        ax.plot([0,1],[0,1],'--',color='gray',lw=1,label='Ideal')
        ax.plot([float(b['probability']) for b in subset],[float(b['observed_benefit']) for b in subset],'o-',label='Frozen v2')
        prior=np.average([float(b['observed_benefit']) for b in subset],weights=[int(b['count']) for b in subset])
        ax.plot(0,prior,'^',color='black',label='Always predict no benefit')
        ax.set(xlim=(0,1),ylim=(0,1),xlabel='Predicted benefit probability',ylabel='Observed local-MSE benefit',title=f'{mode}: new 288 frames')
        ax.legend(frameon=False,fontsize=7);ax.grid(alpha=.2)
    fig.tight_layout();save(fig,out,'reliability_extension')
    # A compact numerical overview keeps paired PSNR and LPIPS on separate scales.
    methods=['old_hybrid','basicvsr_pp','full_system','learned_no_semantic','learned_no_temporal','uniform_pp_gan']
    labels=['Old hybrid','BasicVSR++','Full','No semantics','No smoothing','Uniform 50%']
    fig,axes=plt.subplots(2,2,figsize=(7,4.0))
    for col,mode in enumerate(['clean','stress']):
        for row,key in enumerate(['psnr','lpips']):
            values=[float(next(r for r in aggregate if r['mode']==mode and r['method']==m)[key]) for m in methods]
            ax=axes[row,col];ax.bar(range(6),values,color=['#8c8c8c','#3979ad','#d46a38','#9b9b9b','#aaa','#bbb'])
            ax.set_xticks(range(6),labels,rotation=30,ha='right',fontsize=6.5);ax.set_title(f'{mode}: {key.upper()} '+('(higher better)' if key=='psnr' else '(lower better)'))
            ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
            for i,v in enumerate(values):ax.text(i,v,f'{v:.3f}',ha='center',va='bottom',fontsize=6.5)
            ax.set_ylim(0,max(values)*1.18)
    fig.tight_layout();save(fig,out,'component_comparison')
    (out/'selections.json').write_text(json.dumps(selections,indent=2))
    print(f'Created 12 figure pairs and selection manifest under {out}')


if __name__=='__main__':main()

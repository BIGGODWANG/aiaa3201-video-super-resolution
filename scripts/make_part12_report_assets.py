import os
os.environ.setdefault('MPLCONFIGDIR','tmp/matplotlib_part12')
import json,hashlib
from pathlib import Path
import numpy as np,torch,cv2,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from vsr_project.edvr import load_edvr
from vsr_project.io import read_rgb
OUT=Path('results/part12_report');OUT.mkdir(exist_ok=True)
torch.set_num_threads(4)
checkpoint=Path('checkpoints/edvrm_x4_8x4_600k_reds_20210625-e29b71b5.pth')
model=load_edvr(checkpoint,torch.device('cuda'))
record={}
def capture(module,args):
    x=args[0];n,t,c,h,w=x.shape
    ref=module.temporal_attn1(x[:,module.center_frame_idx].clone())
    embed=module.temporal_attn2(x.reshape(-1,c,h,w)).reshape(n,t,c,h,w)
    a=torch.sigmoid((embed*ref[:,None]).sum(2))[0].float().cpu().numpy()
    record['attention']=a
handle=model.fusion.register_forward_pre_hook(capture)
lr=np.stack([read_rgb(Path('data/REDS4/sharp_bicubic/000')/f'{i:08d}.png') for i in range(15,20)])
with torch.inference_mode():model(torch.from_numpy(lr.transpose(0,3,1,2))[None].cuda())
handle.remove();a=record['attention'];np.save(OUT/'edvr_000_17_temporal_attention.npy',a)
fig,axes=plt.subplots(2,5,figsize=(12,4.6))
for i in range(5):
    axes[0,i].imshow(lr[i]);axes[0,i].set_title(f'LR frame {15+i}'+(' (reference)' if i==2 else ''),fontsize=10)
    im=axes[1,i].imshow(a[i],vmin=0,vmax=1,cmap='viridis');axes[1,i].set_title(f'mean gate {a[i].mean():.3f}',fontsize=10)
    for r in range(2):axes[r,i].axis('off')
fig.subplots_adjust(left=.02,right=.91,bottom=.1,top=.9,wspace=.05,hspace=.16)
fig.colorbar(im,cax=fig.add_axes([.93,.15,.012,.62]),label='sigmoid temporal gate [0,1]')
fig.suptitle('EDVR actual temporal gates | REDS4 000, target 17, neighbors 15-19',fontsize=13)
fig.savefig(OUT/'edvr_attention.pdf',bbox_inches='tight');fig.savefig(OUT/'edvr_attention.png',dpi=140,bbox_inches='tight');plt.close(fig)
with checkpoint.open('rb') as f:weightsha=hashlib.file_digest(f,'sha256').hexdigest()
(OUT/'attention_protocol.json').write_text(json.dumps({'sequence':'000','target':17,'neighbors':[15,16,17,18,19],'precision':'FP32','checkpoint_sha256':weightsha,'definition':'sigmoid channel-dot-product correlation from actual aligned features, before feature gating; not softmax or calibrated probability','means':[float(v.mean()) for v in a],'range':[float(a.min()),float(a.max())],'training':False,'limits':'single descriptive window, no component ablation, not proof that gates identify occlusion or cause benchmark gains'},indent=2))
fig,axes=plt.subplots(2,5,figsize=(12,3.8))
for r,scene in enumerate(['000','011']):
    paths=[Path('results/reds4_full/sequences')/scene/'gt/00000017.png']+[Path('results/reds4_full/sequences')/scene/m/'frames/00000017.png' for m in ['bicubic','compact_edsr','edvr']]+[Path('results/part2_tecogan_reds4_raw_v2/sequences')/scene/'tecogan/frames/00000017.png']
    for c,p in enumerate(paths):
        b=read_rgb(p);axes[r,c].imshow(b[200:380,480:800]);axes[r,c].set_xticks([]);axes[r,c].set_yticks([])
        if r==0:axes[r,c].set_title(['GT','Bicubic','Compact EDSR','EDVR','TecoGAN raw v2'][c],fontsize=10)
        if c==0:axes[r,c].set_ylabel(scene+' / 17')
fig.subplots_adjust(left=.04,right=1,top=.89,bottom=.03,wspace=.02,hspace=.05)
fig.savefig(OUT/'paired_crops.pdf',bbox_inches='tight');fig.savefig(OUT/'paired_crops.png',dpi=160,bbox_inches='tight');plt.close(fig)
print('Part 1/2 assets complete',a.mean(axis=(1,2)).tolist())

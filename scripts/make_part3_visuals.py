"""Presentation-only render of verified experiment files; no model inference."""
import os
os.environ.setdefault('MPLCONFIGDIR','tmp/matplotlib_visuals_part3')
import json,csv,hashlib
from pathlib import Path
import cv2,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyBboxPatch,FancyArrowPatch
from matplotlib.colors import ListedColormap
OUT=Path('results/visuals_part3_v1')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,'savefig.facecolor':'white','pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
COLORS={'basicvsr_pp':'#3B6FB6','tecogan':'#D58A36','vgg_hard':'#8C94A3','vgg_hard_semantic':'#2F8B74'}
LABELS={'basicvsr_pp':'BasicVSR++','tecogan':'TecoGAN','vgg_hard':'Hard selection','vgg_hard_semantic':'Hard + semantics'}
METHODS=list(COLORS)
DATASETS={'reds4':('REDS4',Path('results/vgg_hard_route_v2'),Path('data/REDS4/GT')),'reds_val':('REDS validation',Path('results/vgg_hard_reds_val_v2'),Path('data/reds_val_part12/GT'))}
def rgb(path):
    b=cv2.imread(str(path));assert b is not None,path
    return cv2.cvtColor(b,cv2.COLOR_BGR2RGB)
def savefig(fig,base,vector=False):
    fig.savefig(str(base)+'.png',dpi=180,bbox_inches='tight',pad_inches=.12)
    if vector:
        fig.savefig(str(base)+'.pdf',bbox_inches='tight',pad_inches=.12)
        fig.savefig(str(base)+'.svg',bbox_inches='tight',pad_inches=.12)
    plt.close(fig)
def flowchart():
    fig,ax=plt.subplots(figsize=(14,6.1));ax.set(xlim=(0,14),ylim=(0,6));ax.axis('off')
    def box(x,y,w,h,title,sub,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.08,rounding_size=.12',facecolor=color,edgecolor='#CAD2DC',linewidth=1))
        ax.text(x+w/2,y+h*.64,title,ha='center',va='center',fontsize=11,fontweight='bold',color='#203047')
        ax.text(x+w/2,y+h*.27,sub,ha='center',va='center',fontsize=8.5,color='#46576A')
    def arrow(points,color='#738297'):
        for p,q in zip(points[:-2],points[1:-1]):ax.plot([p[0],q[0]],[p[1],q[1]],color=color,lw=1.4)
        ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',mutation_scale=11,color=color,lw=1.4))
    ax.text(.1,5.68,'PIXEL-WISE EXPERT SELECTION',fontsize=19,fontweight='bold',color='#203047')
    ax.text(.1,5.27,'One LR sequence  /  frozen pretrained experts  /  binary output selection',fontsize=11,color='#68798C')
    box(.15,2.65,1.3,.9,'LR video','same input','#EDF1F7')
    box(2.2,3.9,2.1,.85,'BasicVSR++','fidelity expert','#E7EFFA')
    box(2.2,1.8,2.1,.85,'TecoGAN','generative expert','#FBF0E2')
    box(5.1,3.9,2.2,.85,'Frozen VGG16','relu3_3 features','#EEEBF8')
    box(8.1,3.9,2.0,.85,'Disagreement D','0-1 feature distance','#EEEBF8')
    box(10.85,3.9,2.0,.85,'High ambiguity','D > 0.1','#EEEBF8')
    box(5.1,1.1,4.0,1.0,'Semantic permission','texture > 0.5; exclude detected text / face / person','#E6F2EE')
    box(10.4,1.1,2.6,1.0,'Binary selector M','ambiguity AND permission','#E6F2EE')
    arrow([(1.45,3.3),(1.8,3.3),(1.8,4.32),(2.12,4.32)])
    arrow([(1.45,2.95),(1.8,2.95),(1.8,2.22),(2.12,2.22)])
    arrow([(4.3,4.32),(5.02,4.32)],COLORS['basicvsr_pp'])
    arrow([(4.3,2.22),(4.7,2.22),(4.7,4.08),(5.02,4.08)],COLORS['tecogan'])
    arrow([(7.3,4.32),(8.02,4.32)]);arrow([(10.1,4.32),(10.77,4.32)])
    arrow([(4.3,4.55),(4.65,4.55),(4.65,1.6),(5.02,1.6)],COLORS['basicvsr_pp'])
    arrow([(9.1,1.6),(10.32,1.6)],COLORS['vgg_hard_semantic'])
    arrow([(12.93,4.32),(13.45,4.32),(13.45,1.6),(13.08,1.6)],COLORS['vgg_hard_semantic'])
    arrow([(11.7,2.18),(11.7,2.47)],COLORS['vgg_hard_semantic'])
    box(5.1,2.55,7.9,.65,'HR output: exact expert-pixel copy','M = 1: TecoGAN     |     M = 0: BasicVSR++','#F6F8FB')
    ax.text(.15,.32,'No output averaging. Thresholds are fixed before evaluation. GT is used for evaluation only.',fontsize=10,color='#68798C')
    savefig(fig,OUT/'01_pipeline',True)
def rois(gt):
    # Model-independent selection: GT gradient only; same boxes for all methods.
    gray=cv2.cvtColor(gt,cv2.COLOR_RGB2GRAY).astype(np.float32)/255
    energy=np.abs(cv2.Sobel(gray,cv2.CV_32F,1,0))+np.abs(cv2.Sobel(gray,cv2.CV_32F,0,1))
    h,w=gray.shape;rw,rh=192,144;candidates=[]
    for y in range(24,h-rh-24,48):
        for x in range(24,w-rw-24,64):candidates.append((float(energy[y:y+rh,x:x+rw].mean()),x,y))
    candidates.sort(reverse=True);chosen=[]
    for score,x,y in candidates:
        if all(abs(x-a)>=rw or abs(y-b)>=rh for a,b,_,_ in chosen):chosen.append((x,y,rw,rh))
        if len(chosen)==2:break
    assert len(chosen)==2;return chosen
def photo(ax,image,title,color='#203047',boxes=None):
    ax.imshow(image,interpolation='nearest');ax.set_title(title,color=color,fontweight='bold',pad=5);ax.axis('off')
    if boxes:
        for i,(x,y,w,h) in enumerate(boxes):
            c=['#E14869','#7256BC'][i];ax.add_patch(Rectangle((x,y),w,h,fill=False,edgecolor=c,lw=1.4));ax.text(x+3,y+17,'AB'[i],color='white',fontsize=9,fontweight='bold',bbox={'facecolor':c,'edgecolor':'none','pad':2})
def metric_axes(fig,grids,rows):
    for col,(key,title,fmt) in enumerate([('psnr','PSNR  higher','.2f'),('ssim','SSIM  higher','.4f'),('lpips','LPIPS  lower','.4f'),('tlpips_error','Temporal error  lower','.4f')]):
        ax=fig.add_subplot(grids[0,col]);values=[float(rows[m][key]) for m in METHODS]
        ax.barh(range(4),values,color=[COLORS[m] for m in METHODS],height=.57)
        ax.set_yticks(range(4),['PP','TecoGAN','Hard','Hard + sem.']);ax.invert_yaxis();ax.set_title(title,fontweight='bold',loc='left',pad=9)
        ax.set_xlim(0,max(values)*1.26);ax.grid(axis='x',color='#E9EDF2',lw=.6);ax.set_axisbelow(True);ax.tick_params(axis='both',length=0,labelsize=8)
        ax.spines['left'].set_visible(False);ax.spines['bottom'].set_color('#D8DFE8')
        for i,v in enumerate(values):ax.text(v+max(values)*.02,i,format(v,fmt),va='center',fontsize=8)
def case(dataset,scene,source,gtroot,rows):
    label=DATASETS[dataset][0];dest=OUT/dataset/scene;dest.mkdir(parents=True,exist_ok=True)
    first=next(iter(rows.values()));start=int(first.get('start_frame',14));end=start+6;frame=start+3
    gt=rgb(gtroot/scene/f'{frame:08d}.png');imgs=[gt]
    for m in METHODS:
        filename=f'{m}_{frame:08d}.png' if dataset=='reds_val' else f'{m}_17.png'
        imgs.append(rgb(source/scene/filename))
    titles=['GT']+[LABELS[m] for m in METHODS];colors=['#203047']+[COLORS[m] for m in METHODS];boxes=rois(gt)
    with np.load(source/scene/'maps.npz') as data:
        d=data['uncertainty'][3];raw=data['raw_tecogan_selector'][3];select=data['semantic_tecogan_selector'][3];elig=data['eligible'][3];prot=data['protected'][3]
    # Standalone zoom comparison: full context plus two corresponding patches.
    fig=plt.figure(figsize=(13.8,7.0));gs=fig.add_gridspec(3,5,height_ratios=[1.5,1,1],hspace=.17,wspace=.035,left=.025,right=.99,top=.88,bottom=.10)
    fig.text(.025,.96,f'{label}  /  {scene}  /  frame {frame}',fontsize=16,fontweight='bold',color='#203047')
    fig.text(.025,.915,'CORRESPONDING DETAIL COMPARISON',fontsize=9,color='#738297')
    for c,img in enumerate(imgs):photo(fig.add_subplot(gs[0,c]),img,titles[c],colors[c],boxes)
    for r,(x,y,w,h) in enumerate(boxes,1):
        for c,img in enumerate(imgs):photo(fig.add_subplot(gs[r,c]),img[y:y+h,x:x+w],('Patch '+'AB'[r-1]) if c==0 else '',colors[c])
    fig.text(.025,.035,'A/B: same 192 x 144 HR crops in every column; chosen from GT gradient energy only, never model scores.\nNearest-neighbor display zoom; no sharpening. This representative frame is not a seven-frame aggregate score.',fontsize=9,color='#68798C')
    savefig(fig,dest/'02_zoom_comparison')
    # Explicit, continuous uncertainty and binary decisions, shared scale across cases.
    fig,axes=plt.subplots(2,3,figsize=(12.5,6.4));fig.subplots_adjust(left=.02,right=.98,top=.85,bottom=.10,wspace=.08,hspace=.16)
    fig.text(.025,.95,f'{label}  /  {scene}  /  frame {frame}',fontsize=16,fontweight='bold',color='#203047')
    labels=['01  Reference view','02  VGG disagreement D','03  High ambiguity: D > 0.1','04  Eligible texture','05  Detected protection','06  Final TecoGAN selector']
    for ax,title,image,index in zip(axes.flat,labels,[imgs[1],d,raw,elig,prot,select],range(6)):
        if index==0:ax.imshow(image)
        else:ax.imshow(image,cmap='viridis' if index==1 else 'gray',vmin=0,vmax=1,interpolation='nearest')
        ax.set_title(title,loc='left',fontsize=10,fontweight='bold');ax.axis('off')
    cax=fig.add_axes([.38,.075,.22,.012]);fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0,1),cmap='viridis'),cax=cax,orientation='horizontal',ticks=[0,.5,1])
    fig.text(.025,.025,'D is a disagreement proxy (0-1). Binary maps: white = true. In the final selector, white copies TecoGAN; black copies PP.',fontsize=9,color='#68798C')
    savefig(fig,dest/'03_uncertainty_and_selection')
    # Single per-video evidence sheet, with independent frame/range labels.
    fig=plt.figure(figsize=(13.8,10.8));fig.text(.025,.975,f'{label}  /  {scene}',fontsize=18,fontweight='bold',color='#203047')
    fig.text(.025,.945,f'Metrics: frames {start}-{end}, 7 corresponding GT targets, 6 temporal pairs  |  Images and maps: frame {frame}',fontsize=10,color='#68798C')
    gs=fig.add_gridspec(4,1,height_ratios=[1.32,.96,1.1,1.1],left=.04,right=.985,top=.91,bottom=.09,hspace=.32)
    imagegrid=gs[0].subgridspec(1,5,wspace=.035);zoomgrid=gs[1].subgridspec(1,5,wspace=.035)
    for c,img in enumerate(imgs):
        photo(fig.add_subplot(imagegrid[0,c]),img,titles[c],colors[c],[boxes[0]])
        x,y,w,h=boxes[0];photo(fig.add_subplot(zoomgrid[0,c]),img[y:y+h,x:x+w],'Patch A' if c==0 else '',colors[c])
    metric_axes(fig,gs[2].subgridspec(1,4,wspace=.65),rows)
    mapsgrid=gs[3].subgridspec(1,4,wspace=.05)
    for i,(title,map_) in enumerate(zip(['VGG disagreement D','Texture permission','Detected protection','Final selector'],[d,elig,prot,select])):
        ax=fig.add_subplot(mapsgrid[0,i]);photo(ax,np.zeros_like(imgs[0]),title)
        im=ax.imshow(map_,cmap='viridis' if i==0 else 'gray',vmin=0,vmax=1,interpolation='nearest')
        if i==0:fig.colorbar(im,ax=ax,orientation='horizontal',fraction=.065,pad=.04,ticks=[0,.5,1])
    fig.text(.025,.025,'Standard x4 input; RGB metric crop 4. All panels use the same scene/frame coordinates. D scale fixed at 0-1 across videos.\nBinary selector: white = TecoGAN, black = PP. All four metrics are reported; temporal distance error alone does not establish absence of flicker.',fontsize=9,color='#68798C')
    savefig(fig,dest/'04_evidence_sheet')
    return {'dataset':dataset,'scene':scene,'metrics_frames':[start,end],'reference':'matching GT at each scored frame','representative_frame':frame,'patches_xywh':boxes,'patch_selection':'highest GT-only gradient energy on fixed grid, two non-overlapping 192x144 patches','source':str(source),'directory':str(dest)}
def review_video(dataset,scene,source,gtroot,entry):
    dest=OUT/'videos';dest.mkdir(exist_ok=True)
    start,end=entry['metrics_frames'];frame_ids=list(range(start,end+1))
    methods=METHODS;decoded=[]
    for m in methods:
        cap=cv2.VideoCapture(str(source/scene/(m+'.mp4')));frames=[]
        while True:
            ok,b=cap.read()
            if not ok:break
            frames.append(b)
        cap.release();assert len(frames)==7;decoded.append(frames)
    with np.load(source/scene/'maps.npz') as maps:selector=maps['semantic_tecogan_selector'].astype(np.uint8)
    grids=[]
    for i,fid in enumerate(frame_ids):
        gt=cv2.imread(str(gtroot/scene/f'{fid:08d}.png'));assert gt is not None
        selector_rgb=np.where(selector[i,...,None]>0,np.array([54,138,213],np.uint8),np.array([182,111,59],np.uint8))
        # BGR selector colors correspond to the same amber/blue expert palette.
        images=[gt,decoded[0][i],decoded[1][i],decoded[2][i],decoded[3][i],selector_rgb]
        titles=['GT','BasicVSR++','TecoGAN','Hard selection','Hard + semantics','Selector: blue PP / amber TecoGAN']
        panels=[]
        for b,title in zip(images,titles):
            tile=np.full((396,640,3),248,np.uint8);tile[36:]=cv2.resize(b,(640,360),interpolation=cv2.INTER_AREA)
            cv2.putText(tile,title,(12,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(60,48,32),1,cv2.LINE_AA);panels.append(tile)
        grid=np.vstack([np.hstack(panels[:3]),np.hstack(panels[3:])]);canvas=np.full((834,1920,3),248,np.uint8);canvas[42:]=grid
        cv2.putText(canvas,f'{DATASETS[dataset][0]} {scene} | frame {fid} | synchronized methods',(12,29),cv2.FONT_HERSHEY_SIMPLEX,.7,(60,48,32),1,cv2.LINE_AA);grids.append(canvas)
    outputs=[]
    for mode,hold,cycles in [('native',1,1),('slow_loop',4,3)]:
        path=dest/f'{dataset}_{scene}_{mode}.mp4';writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),24,(1920,834));assert writer.isOpened()
        for cycle in range(cycles):
            for g in grids:
                marked=g.copy()
                playback='24 fps assumed | native' if mode=='native' else f'24 fps assumed | 4x held frames | loop {cycle+1}/3'
                cv2.putText(marked,playback,(1250,28),cv2.FONT_HERSHEY_SIMPLEX,.53,(60,48,32),1,cv2.LINE_AA)
                for _ in range(hold):writer.write(marked)
        writer.release();cap=cv2.VideoCapture(str(path));count=0
        while cap.read()[0]:count+=1
        cap.release();assert count==7*hold*cycles
        outputs.append({'file':str(path),'decoded_frames':count,'fps':24,'fps_note':'24 assumed playback; slow repeats frames four times and clip three times; no interpolation','encoding':'existing method MP4s decoded and re-encoded; PNGs preferred for detail'})
    return outputs
def main():
    OUT.mkdir(exist_ok=True);flowchart();entries=[];sources=[];videos=[]
    for dataset,(label,source,gtroot) in DATASETS.items():
        with (source/'metrics.csv').open() as f:all_rows=list(csv.DictReader(f))
        scenes=sorted({r['scene'] for r in all_rows})
        assert len(all_rows)==len(scenes)*4
        for scene in scenes:
            rows={r['method']:r for r in all_rows if r['scene']==scene};entry=case(dataset,scene,source,gtroot,rows);entries.append(entry)
            if (dataset=='reds4' and scene in ['000','011']) or (dataset=='reds_val' and scene in ['000','010','020']):videos+=review_video(dataset,scene,source,gtroot,entry)
            print(dataset,scene,'visuals complete',flush=True)
        with (source/'metrics.csv').open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        sources.append({'dataset':dataset,'metrics':str(source/'metrics.csv'),'sha256':digest,'sequences':len(scenes)})
    manifest={'complete':True,'style':{'expert_colors':COLORS,'uncertainty_colormap':'viridis 0-1','binary_map':'black false, white true','font':'DejaVu Sans','patches':'192x144 HR, same coordinates across methods; nearest-neighbor display'},'sources':sources,'entries':entries,'videos':videos,'model_inference':False,'new_training':False,'report_modified':False}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('COMPLETE',len(entries),'case sets,',len(videos),'decoded review videos',flush=True)
if __name__=='__main__':main()

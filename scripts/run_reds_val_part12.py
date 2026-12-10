"""Six Part 1/2 methods on fixed official REDS validation clips, standard inputs only."""
import os
os.environ.setdefault('USE_TF','0');os.environ.setdefault('MPLCONFIGDIR','tmp/matplotlib_reds_val_part12')
import csv,json,time,hashlib,traceback
from pathlib import Path
import numpy as np,torch,cv2
from vsr_project.baselines import bicubic,lanczos,temporal_average
from vsr_project.models import load_compact_edsr,infer_sequence
from vsr_project.edvr import load_edvr,infer_edvr
from vsr_project.tecogan import load_tecogan,infer_tecogan
from vsr_project.io import load_sequence,write_video,write_rgb
from vsr_project.metrics import evaluate_sequence,crop_border
from vsr_project.perceptual_metrics import LPIPSEvaluator,FIDEvaluator,compute_lpips_metrics
ROOT=Path('data/reds_val_part12');OUT=Path('results/reds_val_part12')
METHODS=['bicubic','lanczos','temporal_aligned','compact_edsr','edvr','tecogan']
WEIGHTS={'compact_edsr':'checkpoints/compact_edsr_x4.pt','edvr':'checkpoints/edvrm_x4_8x4_600k_reds_20210625-e29b71b5.pth','tecogan':'checkpoints/TecoGAN_official_x4.pth'}
def dump(p,x):p.write_text(json.dumps(x,indent=2),encoding='utf-8')
def csvwrite(p,rows):
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    torch.set_num_threads(4);cv2.setNumThreads(2);OUT.mkdir(exist_ok=True)
    if (OUT/'protocol.json').exists():raise FileExistsError('Preserve prior run; use a new version for rerun')
    protocol=json.loads((ROOT/'protocol.json').read_text());manifest=json.loads((ROOT/'manifest.json').read_text());assert manifest['complete']
    for r in manifest['records']:assert sha(r['file'])==r['sha256']
    scenes=protocol['validation'];assert len(scenes)==30
    run={'complete':False,'source':protocol,'methods':METHODS,'scope':'30 official validation sequences x 7 consecutive frames = 210 targets; not full REDS validation','standard_input_only':True,'scale':4,'color_space':'RGB','HR_crop':4,'precision':'AMP for EDVR/TecoGAN; existing compact EDSR inference','weights_sha256':{k:sha(v) for k,v in WEIGHTS.items()},'input_manifest_sha256':sha(ROOT/'manifest.json'),'TecoGAN_feedback':'raw state; output clipped; warmup5','temporal':'adjacent prediction/GT LPIPS distance mismatch within each 7-frame clip (180 total pairs); no inter-clip pairs','FID':'210 paired HR targets; supporting distribution diagnostic, limited sample count','pretraining_caveat':'Published checkpoints may have seen REDS validation during original training; not asserted to be unseen to pretraining. No task-specific fitting here.','fps':'24 assumed for demonstration only','training':False}
    dump(OUT/'protocol.json',run);device=torch.device('cuda');lp=LPIPSEvaluator(device);rows=[];aggregate=[];started=time.time()
    for method in METHODS:
        model=None
        if method=='compact_edsr':model=load_compact_edsr(WEIGHTS[method],4,device)
        elif method=='edvr':model=load_edvr(WEIGHTS[method],device)
        elif method=='tecogan':model=load_tecogan(WEIGHTS[method],device)
        fid=FIDEvaluator(device)
        for scene in scenes:
            lr=load_sequence(ROOT/'LR'/scene);gt=load_sequence(ROOT/'GT'/scene)
            assert len(lr)==len(gt)==7 and gt.shape[1:3]==(lr.shape[1]*4,lr.shape[2]*4)
            torch.cuda.synchronize();tick=time.time()
            if method=='bicubic':pred=bicubic(lr,4)
            elif method=='lanczos':pred=lanczos(lr,4)
            elif method=='temporal_aligned':pred=temporal_average(lr,4,align=True)
            elif method=='compact_edsr':pred=infer_sequence(model,lr,device)
            elif method=='edvr':pred=infer_edvr(model,lr,device,batch_size=1)
            else:pred=infer_tecogan(model,lr,device)
            torch.cuda.synchronize();elapsed=time.time()-tick;assert np.isfinite(pred).all()
            metrics=evaluate_sequence(pred,gt,crop=4)
            p=crop_border(pred,4);g=crop_border(gt,4)
            metrics.update(compute_lpips_metrics(p,g,device,batch_size=2,evaluator=lp));fid.update(p,g,batch_size=2)
            assert all(np.isfinite(metrics[k]) for k in ['psnr','ssim','lpips','tlpips_error'])
            rows.append({'source_split':'official_validation','sequence':scene,'start_frame':protocol['starts'][scene],'end_frame':protocol['starts'][scene]+6,'method':method,**metrics,'runtime_seconds':elapsed})
            csvwrite(OUT/'metrics_per_sequence.csv',rows)
            dest=OUT/'videos'/scene;write_video(dest/(method+'.mp4'),pred,fps=24);write_rgb(dest/(method+'_center.png'),pred[3])
            cap=cv2.VideoCapture(str(dest/(method+'.mp4')));n=0
            while cap.read()[0]:n+=1
            cap.release();assert n==7
            print(method,scene,'done',flush=True)
        selected=[r for r in rows if r['method']==method]
        summary={'method':method,'sequences':30,'frames':210,'temporal_pairs':180}
        for k in ['psnr','ssim','lpips','tlpips_error','tlpips_pred','tlpips_gt']:summary[k]=float(np.mean([r[k] for r in selected]))
        summary['fid']=fid.compute();aggregate.append(summary);csvwrite(OUT/'metrics_aggregate.csv',aggregate)
        del fid,model;torch.cuda.empty_cache()
        run['completed_methods']=[r['method'] for r in aggregate];dump(OUT/'protocol.json',run)
    assert len(rows)==180 and len(aggregate)==6
    run.update(complete=True,total_method_targets=1260,elapsed_seconds=time.time()-started,all_180_videos_decoded=True);dump(OUT/'protocol.json',run)
    print('COMPLETE',json.dumps(aggregate),flush=True)
if __name__=='__main__':
    try:main()
    except Exception as e:
        OUT.mkdir(exist_ok=True);dump(OUT/'error.json',{'error':str(e),'traceback':traceback.format_exc()});raise

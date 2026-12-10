"""Evaluate exactly the six final Part 1/2 methods on paired x4 frame folders."""
import argparse,csv,json,time
from pathlib import Path
import numpy as np,torch
from vsr_project.baselines import bicubic,lanczos,temporal_average
from vsr_project.models import load_compact_edsr,infer_sequence
from vsr_project.edvr import load_edvr,infer_edvr
from vsr_project.tecogan import load_tecogan,infer_tecogan
from vsr_project.io import load_sequence,write_sequence,write_video
from vsr_project.metrics import evaluate_sequence,crop_border
from vsr_project.perceptual_metrics import LPIPSEvaluator,FIDEvaluator,compute_lpips_metrics
from vsr_project.pipeline import select_device
METHODS=['bicubic','lanczos','temporal_aligned','compact_edsr','edvr','tecogan']
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--gt-root',type=Path,required=True);p.add_argument('--lr-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='auto');p.add_argument('--batch-size',type=int,default=2);p.add_argument('--fps',type=float,default=24);p.add_argument('--compute-fid',action='store_true');p.add_argument('--fp32',action='store_true');p.add_argument('--max-frames',type=int);p.add_argument('--no-videos',action='store_true');a=p.parse_args()
 if a.output.exists() and any(a.output.iterdir()):raise FileExistsError('Use a new output directory')
 a.output.mkdir(parents=True,exist_ok=True);device=select_device(a.device);torch.set_num_threads(4)
 scenes=[a.gt_root] if any(a.gt_root.glob('*.png')) else sorted(x for x in a.gt_root.iterdir() if x.is_dir())
 lp=LPIPSEvaluator(device);rows=[];aggregates=[]
 for method in METHODS:
  model=None
  if method=='compact_edsr':model=load_compact_edsr(Path('checkpoints/compact_edsr_x4.pt'),4,device)
  elif method=='edvr':model=load_edvr(Path('checkpoints/edvrm_x4_8x4_600k_reds_20210625-e29b71b5.pth'),device)
  elif method=='tecogan':model=load_tecogan(Path('checkpoints/TecoGAN_official_x4.pth'),device)
  fid=FIDEvaluator(device) if a.compute_fid else None
  for gt_dir in scenes:
   lr_dir=a.lr_root if len(scenes)==1 and any(a.lr_root.glob('*.png')) else a.lr_root/gt_dir.name
   gt=load_sequence(gt_dir);lr=load_sequence(lr_dir)
   if a.max_frames:gt,lr=gt[:a.max_frames],lr[:a.max_frames]
   assert len(gt)==len(lr) and gt.shape[1:3]==(lr.shape[1]*4,lr.shape[2]*4)
   tick=time.perf_counter()
   if method=='bicubic':pred=bicubic(lr,4)
   elif method=='lanczos':pred=lanczos(lr,4)
   elif method=='temporal_aligned':pred=temporal_average(lr,4,align=True)
   elif method=='compact_edsr':pred=infer_sequence(model,lr,device)
   elif method=='edvr':pred=infer_edvr(model,lr,device,batch_size=a.batch_size,use_amp=not a.fp32)
   else:pred=infer_tecogan(model,lr,device,use_amp=not a.fp32)
   elapsed=time.perf_counter()-tick;metrics=evaluate_sequence(pred,gt,crop=4);pr=crop_border(pred,4);gr=crop_border(gt,4)
   metrics.update(compute_lpips_metrics(pr,gr,device,batch_size=a.batch_size,evaluator=lp))
   if fid:fid.update(pr,gr,batch_size=a.batch_size)
   rows.append({'sequence':gt_dir.name,'method':method,**metrics,'runtime_seconds':elapsed});dest=a.output/'sequences'/gt_dir.name/method;write_sequence(dest/'frames',pred)
   if not a.no_videos:write_video(dest/(method+'.mp4'),pred,a.fps)
   print(method,gt_dir.name,'complete',flush=True)
  selected=[r for r in rows if r['method']==method];n=sum(r['frames'] for r in selected);summary={'method':method,'frames':n}
  for k in ['psnr','ssim','lpips','tlpips_error']:summary[k]=float(np.average([r[k] for r in selected],weights=[r['frames'] for r in selected]))
  if fid:summary['fid']=fid.compute()
  aggregates.append(summary);del model,fid
  if device.type=='cuda':torch.cuda.empty_cache()
 for name,data in [('metrics_per_sequence.csv',rows),('metrics_aggregate.csv',aggregates)]:
  with (a.output/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 (a.output/'protocol.json').write_text(json.dumps({'methods':METHODS,'RGB_crop':4,'scale':4,'amp':not a.fp32,'fps_playback':a.fps,'training':False},indent=2))
if __name__=='__main__':main()

"""Export all six mandatory-method Vimeo videos without recomputing metrics."""
from pathlib import Path
import argparse, csv, hashlib, json, os, time, zipfile
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from vsr_project.baselines import bicubic,lanczos,temporal_average
from vsr_project.io import write_video

ROOT='vimeo_super_resolution_test/'
DEST=Path('results/mandatory_videos_complete/vimeo')
ARCHIVE=None
def init_cpu(path):
    global ARCHIVE
    cv2.setNumThreads(1);ARCHIVE=zipfile.ZipFile(path)
def read_lr(archive,sequence):
    return np.stack([cv2.cvtColor(cv2.imdecode(np.frombuffer(archive.read(ROOT+f'low_resolution/{sequence}/im{i}.png'),np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB).astype(np.float32)/255 for i in range(1,8)])
def verify(path,frames=7):
    cap=cv2.VideoCapture(str(path));n=0;shape=None
    while True:
        ok,x=cap.read()
        if not ok:break
        n+=1;shape=x.shape[:2]
    fps=cap.get(cv2.CAP_PROP_FPS);cap.release()
    assert n==frames and shape==(256,448) and abs(fps-24)<.01,(path,n,shape,fps)
def export(method,pred,path):
    assert np.isfinite(pred).all() and pred.shape==(7,256,448,3)
    tmp=path.with_suffix('.partial.mp4')
    write_video(tmp,pred,fps=24);verify(tmp);tmp.replace(path)
    with path.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    return {'method':method,'file':str(path),'frames':7,'sha256':digest}
def cpu_clip(sequence):
    folder=DEST/sequence.replace('/','_');folder.mkdir(parents=True,exist_ok=True)
    marker=folder/'cpu_complete.json'
    if marker.exists():return sequence
    lr=read_lr(ARCHIVE,sequence);records=[]
    for method,fn in [('bicubic',bicubic),('lanczos',lanczos),('temporal_aligned',temporal_average)]:
        path=folder/(method+'.mp4');records.append(export(method,fn(lr,4),path))
    marker.write_text(json.dumps(records));return sequence
def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['cpu','gpu'],required=True);p.add_argument('--workers',type=int,default=3);p.add_argument('--limit',type=int);a=p.parse_args()
    archive=Path('data/vimeo_super_resolution_test.zip')
    with zipfile.ZipFile(archive) as z:seq=z.read(ROOT+'sep_testlist.txt').decode().splitlines()
    if a.limit:seq=seq[:a.limit]
    DEST.mkdir(parents=True,exist_ok=True);start=time.time()
    status=DEST.parent/(a.mode+'_status.json')
    def progress(n):
        status.write_text(json.dumps({'complete':n==len(seq),'clips':n,'total':len(seq),'mode':a.mode,'seconds':time.time()-start}))
        if n%100==0 or n==1 or n==len(seq):print(a.mode,n,len(seq),round(time.time()-start,1),flush=True)
    if a.mode=='cpu':
        with ProcessPoolExecutor(max_workers=a.workers,initializer=init_cpu,initargs=(str(archive),)) as pool:
            for n,_ in enumerate(pool.map(cpu_clip,seq,chunksize=4),1):progress(n)
    else:
        import torch
        from vsr_project.models import load_compact_edsr,infer_sequence
        from vsr_project.edvr import load_edvr,infer_edvr
        from vsr_project.tecogan import load_tecogan,infer_tecogan
        torch.set_num_threads(2);cv2.setNumThreads(1);device=torch.device('cuda')
        models={'compact_edsr':load_compact_edsr(Path('checkpoints/compact_edsr_x4.pt'),4,device),'edvr':load_edvr(Path('checkpoints/edvrm_x4_8x4_600k_reds_20210625-e29b71b5.pth'),device),'tecogan':load_tecogan(Path('checkpoints/TecoGAN_official_x4.pth'),device)}
        with zipfile.ZipFile(archive) as z:
            for n,sequence in enumerate(seq,1):
                folder=DEST/sequence.replace('/','_');folder.mkdir(parents=True,exist_ok=True);marker=folder/'gpu_complete.json'
                if not marker.exists():
                    lr=read_lr(z,sequence);records=[]
                    for method in models:
                        pred=infer_sequence(models[method],lr,device) if method=='compact_edsr' else infer_edvr(models[method],lr,device,batch_size=2) if method=='edvr' else infer_tecogan(models[method],lr,device)
                        records.append(export(method,pred,folder/(method+'.mp4')))
                    marker.write_text(json.dumps(records))
                progress(n)
    protocol={'complete':True,'mode':a.mode,'clips':len(seq),'frames_per_video':7,'size':[448,256],'fps':24,'fps_note':'playback assumption, not source metadata','precision':'same existing default AMP inference for neural models','TecoGAN':'raw recurrent feedback, five-frame symmetric warm-up','purpose':'complete video exports only; historical paired metrics unchanged','full_decode_on_export':True}
    (DEST.parent/(a.mode+'_protocol.json')).write_text(json.dumps(protocol,indent=2))
if __name__=='__main__':main()

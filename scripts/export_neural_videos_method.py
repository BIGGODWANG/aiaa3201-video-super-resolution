"""Independent neural exporter; identical inference, parallelizable across experts."""
from pathlib import Path
import argparse,hashlib,json,time,zipfile
import cv2,torch
from export_required_videos import ROOT,DEST,read_lr,verify,export
from vsr_project.models import load_compact_edsr,infer_sequence
from vsr_project.edvr import load_edvr,infer_edvr
from vsr_project.tecogan import load_tecogan,infer_tecogan
def main():
    p=argparse.ArgumentParser();p.add_argument('--method',choices=['compact_edsr','edvr','tecogan'],required=True);a=p.parse_args();m=a.method
    torch.set_num_threads(2);cv2.setNumThreads(1);device=torch.device('cuda')
    if m=='compact_edsr':model=load_compact_edsr(Path('checkpoints/compact_edsr_x4.pt'),4,device)
    elif m=='edvr':model=load_edvr(Path('checkpoints/edvrm_x4_8x4_600k_reds_20210625-e29b71b5.pth'),device)
    else:model=load_tecogan(Path('checkpoints/TecoGAN_official_x4.pth'),device)
    status=DEST.parent/(m+'_status.json');tick=time.time()
    with zipfile.ZipFile('data/vimeo_super_resolution_test.zip') as z:
        seq=z.read(ROOT+'sep_testlist.txt').decode().splitlines()
        for n,s in enumerate(seq,1):
            folder=DEST/s.replace('/','_');folder.mkdir(parents=True,exist_ok=True);path=folder/(m+'.mp4');marker=folder/(m+'_complete.json')
            if not marker.exists():
                if path.exists():
                    # Files in this fresh export root are atomically renamed only after full decode.
                    verify(path)
                    with path.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
                    record={'method':m,'file':str(path),'frames':7,'sha256':digest,'reused_current_export':True}
                else:
                    lr=read_lr(z,s)
                    pred=infer_sequence(model,lr,device) if m=='compact_edsr' else infer_edvr(model,lr,device,batch_size=2) if m=='edvr' else infer_tecogan(model,lr,device)
                    record=export(m,pred,path)
                marker.write_text(json.dumps(record))
            if n%100==0 or n==1 or n==len(seq):
                status.write_text(json.dumps({'complete':n==len(seq),'clips':n,'total':len(seq),'method':m,'seconds':time.time()-tick}))
                print(m,n,len(seq),round(time.time()-tick,1),flush=True)
    status.write_text(json.dumps({'complete':True,'clips':len(seq),'total':len(seq),'method':m,'seconds':time.time()-tick}))
if __name__=='__main__':main()

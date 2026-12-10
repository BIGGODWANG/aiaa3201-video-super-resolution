"""Complete missing Wild Part 1 videos with bounded HR memory and unchanged input protocol."""
from pathlib import Path
import argparse,hashlib,json
import cv2,numpy as np
from vsr_project.baselines import lanczos,temporal_average
from vsr_project.io import write_video
def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['cpu','gpu'],required=True);args=p.parse_args()
    cv2.setNumThreads(1);model=None
    if args.mode=='gpu':
        import torch
        from vsr_project.models import load_compact_edsr,infer_sequence
        torch.set_num_threads(2);device=torch.device('cuda');model=load_compact_edsr(Path('checkpoints/compact_edsr_x4.pt'),4,device)
    for scene in ['selfie','keyboard','plant']:
        meta=json.loads((Path('results/wild_refresh')/scene/'manifest.json').read_text())
        source=Path(meta['source'])
        with source.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==meta['source_sha256']
        cap=cv2.VideoCapture(str(source));lr=[]
        while True:
            ok,b=cap.read()
            if not ok:break
            if meta.get('rotation_ccw_degrees')==90:b=cv2.rotate(b,cv2.ROTATE_90_COUNTERCLOCKWISE)
            lr.append(cv2.cvtColor(cv2.resize(b,tuple(meta['input_size']),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB).astype(np.float32)/255)
        cap.release();lr=np.stack(lr);assert len(lr)==meta['frames']
        out=Path('results/mandatory_videos_complete/wild')/scene;out.mkdir(parents=True,exist_ok=True)
        methods=['lanczos','temporal_aligned'] if args.mode=='cpu' else ['compact_edsr']
        for method in methods:
            path=out/(method+'.mp4');marker=out/(method+'.json')
            if marker.exists() and json.loads(marker.read_text()).get('complete'):continue
            def frames():
                for start in range(0,len(lr),8):
                    stop=min(start+8,len(lr))
                    lo=max(start-1,0) if method=='temporal_aligned' else start
                    hi=min(stop+1,len(lr)) if method=='temporal_aligned' else stop
                    pred=temporal_average(lr[lo:hi],4) if method=='temporal_aligned' else lanczos(lr[lo:hi],4) if method=='lanczos' else infer_sequence(model,lr[lo:hi],device)
                    yield from pred[start-lo:stop-lo]
            # io.write_video materializes iterables; stream directly to retain bounded memory.
            writer=cv2.VideoWriter(str(path.with_suffix('.partial.mp4')),cv2.VideoWriter_fourcc(*'mp4v'),meta['fps'],tuple(meta['output_size']))
            assert writer.isOpened();n=0
            try:
                for frame in frames():
                    writer.write(cv2.cvtColor(np.uint8(np.clip(frame,0,1)*255+.5),cv2.COLOR_RGB2BGR));n+=1
            finally:writer.release()
            assert n==len(lr);path.with_suffix('.partial.mp4').replace(path)
            cap=cv2.VideoCapture(str(path));n=0
            while cap.read()[0]:n+=1
            cap.release();assert n==meta['frames']
            marker.write_text(json.dumps({'complete':True,'method':method,'source':meta,'frames':n,'full_decode':True,'chunking':'8 output frames with one-frame halo for temporal radius1; framewise methods no halo','GT':False},indent=2))
            print(scene,method,n,'complete',flush=True)
if __name__=='__main__':main()

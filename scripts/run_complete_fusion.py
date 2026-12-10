"""Stream a real video or frame folder through BasicVSR++ and calibrated semantic fusion."""
import os
os.environ.setdefault('USE_TF','0')
import argparse,json,time
from pathlib import Path
import cv2,numpy as np,torch
from vsr_project.basicvsr_pp import load_basicvsr_pp,infer_basicvsr_pp
from vsr_project.realesrgan import load_realesrgan,infer_realesrgan
from vsr_project.semantic_regions import SemanticRegions
from vsr_project.uncertainty_fusion import CalibratedFusion
from vsr_project.io import list_frames,read_rgb,write_rgb


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--max-frames',type=int,default=120)
    parser.add_argument('--max-width',type=int,default=320)
    parser.add_argument('--fps',type=float,help='Override source playback fps; folder default 24')
    parser.add_argument('--gate-checkpoint',type=Path,default=Path('checkpoints/calibrated_risk_gate_v2.pt'))
    args=parser.parse_args()
    if args.max_frames<2 or args.max_width<64:raise ValueError('Need >=2 frames and width>=64')
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'full_system.mp4').exists():raise FileExistsError('Use a new output directory')
    cap=None
    if args.input.is_dir():
        paths=list_frames(args.input)[:args.max_frames];source_fps=None
        def images():
            for p in paths:yield read_rgb(p)
    else:
        cap=cv2.VideoCapture(str(args.input))
        if not cap.isOpened():raise ValueError(f'Cannot open {args.input}')
        source_fps=cap.get(cv2.CAP_PROP_FPS)
        def images():
            for _ in range(args.max_frames):
                ok,b=cap.read()
                if not ok:break
                yield cv2.cvtColor(b,cv2.COLOR_BGR2RGB).astype(np.float32)/255
    fps=args.fps or (source_fps if source_fps and source_fps>0 else 24)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');torch.set_num_threads(4);cv2.setNumThreads(2)
    pp=load_basicvsr_pp('checkpoints/basicvsr_plusplus_reds4.pth',device)
    gan=load_realesrgan('checkpoints/RealESRGAN_x4plus.pth',device)
    fuser=CalibratedFusion(args.gate_checkpoint,device,SemanticRegions(device))
    writers={};previous_lr=None;previous_weight=None;processed=0;coverage=[];start=time.time()
    def emit(name,rgb):
        if name not in writers:
            h,w=rgb.shape[:2];writer=cv2.VideoWriter(str(args.output/f'{name}.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
            if not writer.isOpened():raise OSError(name)
            writers[name]=writer
        writers[name].write(cv2.cvtColor(np.uint8(np.clip(rgb*255+.5,0,255)),cv2.COLOR_RGB2BGR))
    def process(buffer):
        nonlocal previous_lr,previous_weight,processed
        actual=len(buffer)
        # Repeat a last singleton only for network context; emit it once.
        lr=np.stack(buffer if actual>1 else buffer*2)
        stable=infer_basicvsr_pp(pp,lr,device);perceptual=infer_realesrgan(gan,lr,device,use_amp=False)
        for i in range(actual):
            result,maps=fuser.frame(lr[i],stable[i],perceptual[i],previous_lr,previous_weight)
            for name,frames in [('basicvsr_pp',stable),('realesrgan',perceptual)]:emit(name,frames[i])
            emit('full_system',result)
            emit('bicubic',cv2.resize(lr[i],(result.shape[1],result.shape[0]),interpolation=cv2.INTER_CUBIC))
            for key in ['weight','probability','protected','texture']:
                emit('map_'+key,np.repeat(maps[key][...,None],3,axis=2))
            if processed%30==0:
                write_rgb(args.output/f'frame_{processed:04d}_full.png',result)
                write_rgb(args.output/f'frame_{processed:04d}_stable.png',stable[i])
            coverage.append({k:float(maps[k].mean()) for k in ['weight','protected','texture']})
            previous_lr=lr[i];previous_weight=maps['weight'];processed+=1
        print(f'{processed} frames processed',flush=True)
    buffer=[]
    try:
        for image in images():
            if image.shape[1]>args.max_width:
                h=max(64,round(image.shape[0]*args.max_width/image.shape[1]/2)*2)
                image=cv2.resize(image,(args.max_width,h),interpolation=cv2.INTER_AREA)
            if min(image.shape[:2])<64:raise ValueError('LR frame dimensions must be at least 64; provide a larger source')
            buffer.append(image)
            if len(buffer)==7:process(buffer);buffer=[]
        if buffer:process(buffer)
        if processed<2:raise ValueError('Insufficient source frames')
    finally:
        if cap is not None:cap.release()
        for writer in writers.values():writer.release()
    manifest={'source':str(args.input),'frames':processed,'source_fps':source_fps,'playback_fps':fps,
              'max_width':args.max_width,'gate':str(args.gate_checkpoint),'context':'7-frame chunks, reset per chunk',
              'paired_metrics':'not computed; no genuine HR reference','coverage':coverage,
              'elapsed_seconds':time.time()-start,'complete':True}
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2))


if __name__=='__main__':main()

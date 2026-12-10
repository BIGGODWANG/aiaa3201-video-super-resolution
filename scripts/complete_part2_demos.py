"""Versioned standard-input Part 2 demos; no training or fabricated paired scores."""
import hashlib,json,time,zipfile
from pathlib import Path
import cv2,numpy as np,torch
from vsr_project.edvr import load_edvr,infer_edvr
from vsr_project.tecogan import load_tecogan,infer_tecogan
from vsr_project.io import read_rgb,write_rgb,write_video

OUT=Path('results/part2_standard_v2')
DEVICE=torch.device('cuda')
CK={'edvr':Path('checkpoints/edvrm_x4_8x4_600k_reds_20210625-e29b71b5.pth'),'tecogan':Path('checkpoints/TecoGAN_official_x4.pth')}
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,obj):p.write_text(json.dumps(obj,indent=2),encoding='utf-8')
def verify(path,count,fps,size):
    cap=cv2.VideoCapture(str(path));n=0
    actual_fps=cap.get(cv2.CAP_PROP_FPS)
    while True:
        ok,b=cap.read()
        if not ok:break
        assert b.shape[1::-1]==tuple(size),(path,b.shape,size)
        n+=1
    cap.release();assert n==count,(path,n,count)
    assert abs(actual_fps-fps)<.05
    return {'path':path.as_posix(),'decoded_frames':n,'fps':actual_fps,'size':size}
@torch.inference_mode()
def stream_teco(model,frames):
    x=torch.from_numpy(frames.transpose(0,3,1,2)).to(DEVICE)
    warmup=min(5,len(frames)-1);previous_lr=previous_sr=None
    for pos,i in enumerate(list(range(warmup,0,-1))+list(range(len(frames)))):
        current=x[i:i+1]
        with torch.autocast(device_type=DEVICE.type,dtype=torch.float16,enabled=False):
            raw=model.step(current,previous_lr,previous_sr)
        previous_lr,previous_sr=current,raw
        if pos>=warmup:yield raw.clamp(0,1)[0].permute(1,2,0).float().cpu().numpy()
def run_case(folder,frames,fps,meta,models):
    folder.mkdir(parents=True,exist_ok=True)
    stamp=folder/'manifest.json'
    signature={'source':meta,'frames':len(frames),'fps':fps,'input_shape':list(frames.shape[1:]),'precision':'FP32','feedback':'raw, exports clipped','warmup':5,'weights':{k:sha(v) for k,v in CK.items()},'source_code_sha':sha('src/vsr_project/tecogan.py')}
    if stamp.exists():
        old=json.loads(stamp.read_text())
        if old.get('signature')==signature and old.get('complete'):
            for m in models:verify(folder/(m+'.mp4'),len(frames),fps,[frames.shape[2]*4,frames.shape[1]*4])
            print('verified existing',folder,flush=True);return
        raise FileExistsError(folder)
    checks=[];center=len(frames)//2;start=time.time()
    for method,model in models.items():
        path=folder/(method+'.mp4');size=(frames.shape[2]*4,frames.shape[1]*4)
        writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),fps,size)
        assert writer.isOpened()
        def emit(i,pred):
            assert np.isfinite(pred).all()
            writer.write(cv2.cvtColor(np.uint8(np.clip(pred*255+.5,0,255)),cv2.COLOR_RGB2BGR))
            if i==center:write_rgb(folder/('center_'+method+'.png'),pred)
        try:
            if method=='tecogan':
                for i,pred in enumerate(stream_teco(model,frames)):
                    emit(i,pred)
                    if (i+1)%50==0:print(folder.name,method,i+1,'/',len(frames),flush=True)
            else:
                # Two real context frames at chunk boundaries preserve the 5-frame window.
                for start_i in range(0,len(frames),8):
                    stop=min(len(frames),start_i+8);left=max(0,start_i-2);right=min(len(frames),stop+2)
                    preds=infer_edvr(model,frames[left:right],DEVICE,use_amp=False)
                    for i in range(start_i,stop):emit(i,preds[i-left])
                    if start_i%48==0:print(folder.name,method,stop,'/',len(frames),flush=True)
        finally:writer.release()
        checks.append(verify(path,len(frames),fps,list(size)))
    write_rgb(folder/'center_input.png',frames[center])
    dump(stamp,{'signature':signature,'complete':True,'decode_checks':checks,'center_local_index':center,'paired_metrics':'not computed by demo writer','elapsed_seconds':time.time()-start})
    print('completed',folder,flush=True)
def main():
    torch.set_num_threads(4);cv2.setNumThreads(2);OUT.mkdir(parents=True,exist_ok=True)
    models={'edvr':load_edvr(CK['edvr'],DEVICE),'tecogan':load_tecogan(CK['tecogan'],DEVICE)}
    # Check streamed recurrence against production before using the memory-bounded exporter.
    probe=np.random.default_rng(20261209).random((7,8,8,3),dtype=np.float32)
    np.testing.assert_array_equal(np.stack(list(stream_teco(models['tecogan'],probe))),infer_tecogan(models['tecogan'],probe,DEVICE,use_amp=False))
    # Mandatory real recordings: exactly the already documented orientation, input size and all frames.
    for case in ['selfie','keyboard','plant']:
        meta=json.loads((Path('results/wild_refresh')/case/'manifest.json').read_text())
        source=Path(meta['source']);assert sha(source)==meta['source_sha256']
        cap=cv2.VideoCapture(str(source));fps=cap.get(cv2.CAP_PROP_FPS);frames=[]
        while True:
            ok,b=cap.read()
            if not ok:break
            if meta.get('rotation_ccw_degrees',0)==90:b=cv2.rotate(b,cv2.ROTATE_90_COUNTERCLOCKWISE)
            frames.append(cv2.cvtColor(cv2.resize(b,tuple(meta['input_size']),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB))
        cap.release();assert len(frames)==meta['frames'] and abs(fps-meta['fps'])<.05
        run_case(OUT/'wild'/case,np.stack(frames).astype(np.float32)/255,fps,{k:meta[k] for k in ['source','source_sha256','input_size','frames','fps']}|{'rotation_ccw_degrees':meta.get('rotation_ccw_degrees',0),'GT':False},models)
    with zipfile.ZipFile('data/vimeo_super_resolution_test.zip') as z:
        for folder in sorted(Path('results/vimeo_full/demos').iterdir()):
            seq=folder.name.replace('_','/');prefix='vimeo_super_resolution_test/'
            frames=[]
            for i in range(1,8):
                b=cv2.imdecode(np.frombuffer(z.read(prefix+f'low_resolution/{seq}/im{i}.png'),np.uint8),cv2.IMREAD_COLOR)
                frames.append(cv2.cvtColor(b,cv2.COLOR_BGR2RGB))
            dest=OUT/'vimeo'/folder.name
            run_case(dest,np.stack(frames).astype(np.float32)/255,24,{'sequence':seq,'fps_note':'assumed, matches historical demos','GT':'center only','archive':'data/vimeo_super_resolution_test.zip'},{'tecogan':models['tecogan']})
    for scene in ['000','011','015','020']:
        frames=np.stack([read_rgb(Path('data/REDS4/sharp_bicubic')/scene/f'{i:08d}.png') for i in range(14,21)])
        run_case(OUT/'reds4'/scene,frames,24,{'scene':scene,'frame_range':[14,20],'fps_note':'24 assumed for review','GT':True},models)
    dump(OUT/'complete.json',{'complete':True,'wild_frames':998,'vimeo_demos':8,'reds4_demos':4,'standard_input_only':True,'training':False,'full_benchmark':False})
if __name__=='__main__':main()

"""Assert exact mandatory coverage and consolidate per-expert export verification."""
from pathlib import Path
import csv,hashlib,json
import cv2
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    base=ROOT/'results/mandatory_videos_complete';clips=base/'vimeo';rows=[]
    for method in ['compact_edsr','edvr','tecogan']:
        d=json.loads((base/(method+'_status.json')).read_text());assert d['complete'] and d['clips']==7824
    folders=sorted(p for p in clips.iterdir() if p.is_dir());assert len(folders)==7824
    for folder in folders:
        records=json.loads((folder/'cpu_complete.json').read_text())
        neural=[json.loads((folder/(m+'_complete.json')).read_text()) for m in ['compact_edsr','edvr','tecogan']]
        (folder/'gpu_complete.json').write_text(json.dumps(neural))
        for r in records+neural:
            p=folder/(r['method']+'.mp4');assert sha(p)==r['sha256'] and r['frames']==7
            rows.append({'dataset':'vimeo','scene':folder.name,**r})
    assert len(rows)==46944 and len({(r['scene'],r['method']) for r in rows})==46944
    protocol={'complete':True,'clips':7824,'methods':['bicubic','lanczos','temporal_aligned','compact_edsr','edvr','tecogan'],'videos':46944,'frames_per_video':7,'decoded_frames':46944*7,'size':[448,256],'fps':24,'fps_note':'playback assumption, not source metadata','neural_precision':'unchanged defaults; compact EDSR FP32, EDVR/TecoGAN AMP','edvr_batch_size':2,'TecoGAN':'raw recurrent feedback and five-frame symmetric warm-up','training':False,'metrics_recomputed':False,'full_decode_on_atomic_export':True,'all_final_files_sha256_rechecked':True}
    (base/'gpu_status.json').write_text(json.dumps({'complete':True,'clips':7824,'total':7824}))
    (base/'gpu_protocol.json').write_text(json.dumps(protocol,indent=2))
    with (base/'vimeo_video_inventory.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['dataset','scene','method','file','frames','sha256','reused_current_export'],extrasaction='ignore');w.writeheader();w.writerows(rows)
    wild=[]
    for scene in ['selfie','keyboard','plant']:
        for method in ['lanczos','temporal_aligned','compact_edsr']:
            d=json.loads((base/'wild'/scene/(method+'.json')).read_text());assert d['complete'] and d['full_decode'];wild.append({'scene':scene,'method':method,'frames':d['frames']})
    protocol['wild_completed_missing_videos']=wild
    jobs=[]
    for scene in ['000','011','015','020']:
        for method in protocol['methods']:
            origin=ROOT/('results/part2_tecogan_reds4_raw_v2' if method=='tecogan' else 'results/reds4_full')
            jobs.append((origin/'sequences'/scene/method/(method+'.mp4'),100,24))
    for scene in ['selfie','keyboard','plant']:
        meta=json.loads((ROOT/'results/wild_refresh'/scene/'manifest.json').read_text())
        for method in protocol['methods']:
            origin=ROOT/('results/wild_refresh' if method=='bicubic' else 'results/part2_standard_v2/wild' if method in {'edvr','tecogan'} else 'results/mandatory_videos_complete/wild')
            jobs.append((origin/scene/(method+'.mp4'),meta['frames'],meta['fps']))
    def check(job):
        p,frames,fps=job;cap=cv2.VideoCapture(str(p));n=0
        while True:
            ok,image=cap.read()
            if not ok:break
            assert image.shape[:2]==(720,1280);n+=1
        actual_fps=cap.get(cv2.CAP_PROP_FPS);cap.release()
        assert n==frames and abs(actual_fps-fps)<.05,(p,n,actual_fps)
        return {'file':str(p.relative_to(ROOT)),'decoded_frames':n,'fps':actual_fps,'sha256':sha(p)}
    with ThreadPoolExecutor(max_workers=4) as pool:protocol['reds4_and_wild_full_decode_this_run']=list(pool.map(check,jobs))
    assert len(protocol['reds4_and_wild_full_decode_this_run'])==42
    (base/'verification.json').write_text(json.dumps(protocol,indent=2))
    print('All 46,944 Vimeo videos verified, plus nine missing full-length Wild baselines.',flush=True)
if __name__=='__main__':main()

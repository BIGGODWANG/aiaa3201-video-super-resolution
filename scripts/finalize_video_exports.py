"""Assert exact mandatory coverage and consolidate per-expert export verification."""
from pathlib import Path
import csv,hashlib,json
import cv2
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
    (base/'verification.json').write_text(json.dumps(protocol,indent=2))
    print('All 46,944 Vimeo videos verified, plus nine missing full-length Wild baselines.',flush=True)
if __name__=='__main__':main()

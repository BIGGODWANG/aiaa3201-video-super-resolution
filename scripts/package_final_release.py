"""Build checked GitHub Release assets once every required export is complete."""
from pathlib import Path
import csv,hashlib,json,shutil,zipfile
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'delivery/github_release'
METHODS=['bicubic','lanczos','temporal_aligned','compact_edsr','edvr','tecogan']
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write_zip(name,files,description):
    dest=OUT/name; manifest={n:{'bytes':p.stat().st_size,'sha256':sha(p)} for n,p in files.items()}
    fingerprint=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    receipt=OUT/(name+'.verified.json')
    if dest.exists() and receipt.exists():
        saved=json.loads(receipt.read_text())
        if saved.get('manifest_sha256')==fingerprint and saved['sha256']==sha(dest):
            print(name,'reusing CRC-verified identical archive',flush=True)
            return {k:saved[k] for k in ['files','bytes','sha256','crc_checked']}
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for n,p in sorted(files.items()):z.write(p,n)
        z.writestr('MANIFEST.json',json.dumps(manifest,indent=2))
        z.writestr('README.txt',description+'\n')
    with zipfile.ZipFile(dest) as z:assert z.testzip() is None
    assert dest.stat().st_size<2_000_000_000,(name,'split this asset before upload')
    print(name,round(dest.stat().st_size/2**20,2),'MiB',flush=True)
    result={'files':len(files),'bytes':dest.stat().st_size,'sha256':sha(dest),'crc_checked':True}
    receipt.write_text(json.dumps({**result,'manifest_sha256':fingerprint}))
    return result
def main():
    OUT.mkdir(parents=True,exist_ok=True);assets={};inventory=[]
    root=ROOT/'results/mandatory_videos_complete/vimeo'
    for mode in ['cpu','gpu']:
        state=json.loads((root.parent/(mode+'_status.json')).read_text());assert state['complete'] and state['clips']==7824
    for method in METHODS:
        files={}
        for folder in sorted(root.iterdir()):
            if not folder.is_dir():continue
            marker=json.loads((folder/('cpu_complete.json' if method in METHODS[:3] else 'gpu_complete.json')).read_text())
            record=next(r for r in marker if r['method']==method);p=folder/(method+'.mp4');assert sha(p)==record['sha256']
            files[f'{folder.name}/{method}.mp4']=p
            inventory.append({'dataset':'vimeo','scene':folder.name,'method':method,'frames':7,'fps':24,'file':str(p.relative_to(ROOT)),'sha256':record['sha256']})
        assert len(files)==7824
        assets['vimeo_'+method+'.zip']=write_zip('vimeo_'+method+'.zip',files,'All 7824 supplied Vimeo clips, seven x4 frames each. 448x256, 24fps assumed for playback. Each MP4 fully decoded at export. No adjacent GT exists; metrics use center GT only. Neural models use existing default AMP inference; corrected TecoGAN uses raw recurrent feedback.')
    files={}
    def add(p,n=None):
        assert p.is_file(),p
        files[n or p.relative_to(ROOT).as_posix()]=p
    for scene in ['000','011','015','020']:
        for method in METHODS:
            base=ROOT/('results/part2_tecogan_reds4_raw_v2' if method=='tecogan' else 'results/reds4_full')
            p=base/'sequences'/scene/method/(method+'.mp4');add(p,f'videos/reds4/{scene}/{method}.mp4')
            inventory.append({'dataset':'reds4','scene':scene,'method':method,'frames':100,'fps':24,'file':str(p.relative_to(ROOT)),'sha256':sha(p)})
    for scene in ['selfie','keyboard','plant']:
        meta=json.loads((ROOT/'results/wild_refresh'/scene/'manifest.json').read_text())
        for method in METHODS:
            base=ROOT/('results/wild_refresh' if method=='bicubic' else 'results/part2_standard_v2/wild' if method in {'edvr','tecogan'} else 'results/mandatory_videos_complete/wild')
            p=base/scene/(method+'.mp4');add(p,f'videos/wild/{scene}/{method}.mp4')
            inventory.append({'dataset':'wild','scene':scene,'method':method,'frames':meta['frames'],'fps':meta['fps'],'file':str(p.relative_to(ROOT)),'sha256':sha(p)})
        add(ROOT/'results/part2_standard_v2/wild'/scene/'part2_comparison.mp4',f'videos/wild/{scene}/part2_comparison.mp4')
    for folder in ['vgg_hard_route_v2','vgg_hard_reds_val_v2','reds_val_part12']:
        for p in (ROOT/'results'/folder).rglob('*.mp4'):add(p)
        for p in (ROOT/'results'/folder).iterdir():
            if p.is_file() and p.suffix in {'.csv','.json','.png'} and p.name not in {'environment.json','background_status.json'}:add(p)
    for p in (ROOT/'results/part3_fid_complete').glob('*.json'):add(p)
    visual=ROOT/'results/visuals_part3_v1'
    for p in visual.rglob('*'):
        if p.is_file() and p.suffix in {'.png','.pdf','.svg','.json','.csv','.md','.mp4'}:add(p)
    for p in (ROOT/'benchmarks/final').rglob('*'):
        if p.is_file():add(p)
    for p in (ROOT/'report/final').iterdir():
        if p.is_file():add(p)
    for name in ['docs/FINAL_SUBMISSION_AUDIT.md','docs/AI_USAGE.md','docs/AI_PROMPTS.md','README.md']:add(ROOT/name)
    for mode in ['cpu','gpu']:add(root.parent/(mode+'_protocol.json'))
    for p in (root.parent/'wild').rglob('*.json'):add(p)
    assets['results_visuals_and_other_videos.zip']=write_zip('results_visuals_and_other_videos.zip',files,'Final reports, metrics/protocols, all standard REDS4/Wild six-method outputs, Part 3 7-frame clips and extra REDS validation clips, all 34 scene visual evidence and synchronized views. Vimeo full exports are the six separate method ZIPs. No artificial-damage outputs, raw datasets or third-party downloaded weights.')
    files={}
    for folder in ['vgg_hard_route_v2','vgg_hard_reds_val_v2']:
        for p in (ROOT/'results'/folder).glob('*/maps.npz'):add(p)
    add(ROOT/'checkpoints/compact_edsr_x4.pt')
    for name in ['data/reds_val_part12/protocol.json','data/reds_val_part12/manifest.json','checkpoints/vgg_disagreement/provenance.json']:add(ROOT/name)
    assets['reproducibility_masks_and_compact_model.zip']=write_zip('reproducibility_masks_and_compact_model.zip',files,'Saved float32 uncertainty/Boolean masks, fixed input protocol and the locally trained compact EDSR checkpoint. Other downloaded model weights and datasets use the cited original sources.')
    fields=['dataset','scene','method','frames','fps','file','sha256']
    with (OUT/'required_video_inventory.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(inventory)
    assert len(inventory)==7824*6+4*6+3*6
    verification={'local_materials_complete':True,'mandatory_vimeo_videos':7824*6,'mandatory_reds4_videos':24,'mandatory_wild_videos':18,'part3_fid':{},'assets':assets,'public_release_verified':False,'Canvas':'user submits report only; other material on GitHub'}
    for folder in ['vgg_hard_route_v2','vgg_hard_reds_val_v2']:
        d=json.loads((ROOT/'results/part3_fid_complete'/(folder+'.json')).read_text());assert d['complete'];verification['part3_fid'][folder]={'targets':d['targets'],'fid':d['fid']}
    receipt=OUT/'report_sources.zip.verified.json'
    if receipt.exists():
        saved=json.loads(receipt.read_text());verification['assets']['report_sources.zip']={k:saved[k] for k in ['files','bytes','sha256','crc_checked']}
    (OUT/'release_verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
    shutil.copy2(ROOT/'report/final/Report_EN.pdf',OUT/'Report_EN.pdf')
    with (OUT/'SHA256SUMS.txt').open('w',encoding='utf-8') as f:
        for p in sorted(OUT.iterdir()):
            if p.is_file() and p.name!='SHA256SUMS.txt' and not p.name.endswith('.verified.json'):f.write(sha(p)+'  '+p.name+'\n')
    print('ALL RELEASE ASSETS VERIFIED',flush=True)
if __name__=='__main__':main()

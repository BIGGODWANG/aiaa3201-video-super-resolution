"""Package existing standard artifacts; never infer, train, publish or upload."""
from pathlib import Path
import csv, hashlib, json, zipfile
import cv2

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'delivery'
METHODS={'bicubic','lanczos','temporal_aligned','compact_edsr','edvr','tecogan'}
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    OUT.mkdir(exist_ok=True)
    files={}; videos=[]
    def add(p,name=None):
        assert p.is_file(),p
        name=name or p.relative_to(ROOT).as_posix()
        assert name not in files or files[name]==p,name
        files[name]=p
    def video(p,name):
        add(p,name)
        cap=cv2.VideoCapture(str(p)); ok,frame=cap.read()
        assert ok and frame is not None,p
        videos.append({'archive_path':name,'source':p.relative_to(ROOT).as_posix(),
          'declared_frames':int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
          'width':frame.shape[1],'height':frame.shape[0],'fps':cap.get(cv2.CAP_PROP_FPS),
          'first_frame_decoded':True,'sha256':sha(p)})
        cap.release()
    for p in (ROOT/'report/final').iterdir():
        if p.is_file(): add(p,'reports/'+p.name)
    add(ROOT/'docs/FINAL_SUBMISSION_AUDIT.md','SUBMISSION_AUDIT.md')
    for scene in ['000','011','015','020']:
        for method in sorted(METHODS):
            base=ROOT/('results/part2_tecogan_reds4_raw_v2' if method=='tecogan' else 'results/reds4_full')
            p=base/'sequences'/scene/method/(method+'.mp4')
            video(p,f'videos/reds4/{scene}/{method}.mp4')
    for scene in ['selfie','keyboard','plant']:
        for method in ['edvr','tecogan','part2_comparison']:
            video(ROOT/'results/part2_standard_v2/wild'/scene/(method+'.mp4'),f'videos/wild/{scene}/{method}.mp4')
        video(ROOT/'results/wild_refresh'/scene/'bicubic.mp4',f'videos/wild/{scene}/bicubic.mp4')
    for scene in sorted((ROOT/'results/vimeo_full/demos').iterdir()):
        if not scene.is_dir(): continue
        for method in sorted(METHODS):
            base=ROOT/('results/vimeo_tecogan_raw_v2/demos' if method=='tecogan' else 'results/vimeo_full/demos')
            video(base/scene.name/(method+'.mp4'),f'videos/vimeo_demo_only/{scene.name}/{method}.mp4')
    for folder in ['vgg_hard_route_v2','vgg_hard_reds_val_v2','reds_val_part12']:
        for p in sorted((ROOT/'results'/folder).glob('*/*.mp4')):
            video(p,'videos/'+folder+'/'+p.parent.name+'/'+p.name)
    visual=ROOT/'results/visuals_part3_v1'
    for p in sorted(visual.rglob('*')):
        if not p.is_file() or p.suffix not in {'.png','.pdf','.svg','.csv','.json','.md','.mp4'}: continue
        name='visuals/'+p.relative_to(visual).as_posix()
        if p.suffix=='.mp4': video(p,name)
        else: add(p,name)
    for folder in ['vgg_hard_route_v2','vgg_hard_reds_val_v2','reds_val_part12','vimeo_tecogan_raw_v2','part2_tecogan_reds4_raw_v2','reds4_full','vimeo_full']:
        for p in (ROOT/'results'/folder).iterdir():
            if p.is_file() and p.suffix in {'.csv','.json'} and p.name not in {'environment.json','background_status.json'}:
                add(p,'evidence/'+folder+'/'+p.name)
    for folder in ['reds_val_part12']:
        for name in ['protocol.json','manifest.json']:
            add(ROOT/'data'/folder/name,'evidence/input_protocols/'+folder+'/'+name)
    for name in ['wild_adjacent_lpips.csv','wild_metric_protocol.json','comparison_checks.json']:
        add(ROOT/'results/part2_standard_v2'/name,'evidence/wild/'+name)
    # Keep full CSV provenance, including historical supplemental rows; the report uses its stated six methods.
    with (OUT/'video_inventory.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(videos[0]));w.writeheader();w.writerows(videos)
    add(OUT/'video_inventory.csv','video_inventory.csv')
    link='https://github.com/BIGGODWANG/aiaa3201-video-super-resolution\nVerified 2026-12-10: PRIVATE; latest local code not yet published.\n'
    (OUT/'GITHUB_LINK.txt').write_text(link,encoding='utf-8');add(OUT/'GITHUB_LINK.txt','GITHUB_LINK.txt')
    readme='''# Submission candidate — pending items remain

Read SUBMISSION_AUDIT.md before submitting. This is not an all-requirements-complete release.
Reports: English 8 body + 1 references pages, plus Chinese supplements.
Videos: all currently packaged standard results; Vimeo folder is only 8 demo clips per method, not all 7824.
Wild has bicubic, EDVR and TecoGAN outputs, not the full six-method set. Part 3 clips are the evaluated 7-frame subsets.
GitHub remains private and local code updates are unpublished. Part 3 FID is not evaluated. Canvas upload has not been performed.
Full source CSVs retain historical supplemental rows for provenance; current report selects its six Part 1/2 methods and corrected TecoGAN results.
Video inventory checks container metadata and decodes the first frame this run. Historical full-decode records are separate evidence, not a new full decode.
No raw source code, datasets, downloaded weights, caches or artificial-damage outputs are included.
'''
    (OUT/'README_SUBMISSION.md').write_text(readme,encoding='utf-8');add(OUT/'README_SUBMISSION.md','README.md')
    manifest={name:{'bytes':p.stat().st_size,'sha256':sha(p)} for name,p in files.items()}
    candidate=OUT/'submission_candidate.zip'
    with zipfile.ZipFile(candidate,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for name,p in sorted(files.items()): z.write(p,name)
        z.writestr('MANIFEST.json',json.dumps(manifest,indent=2))
    with zipfile.ZipFile(candidate) as z: assert z.testzip() is None
    source={}
    for folder in ['src','scripts','tests','configs','licenses']:
        for p in (ROOT/folder).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts and (folder in {'licenses','configs'} or p.suffix in {'.py','.ps1'}):source[p.relative_to(ROOT).as_posix()]=p
    for name in ['README.md','requirements.txt','pyproject.toml','THIRD_PARTY.md','data/README.md','checkpoints/README.md','docs/FINAL_SUBMISSION_AUDIT.md','docs/VGG_HARD_ROUTE_V2.md','docs/VGG_DISAGREEMENT_V1.md','docs/PART2_COMPLETION.md']:
        source[name]=ROOT/name
    release=OUT/'source_release_candidate.zip'
    with zipfile.ZipFile(release,'w',zipfile.ZIP_DEFLATED) as z:
        for name,p in sorted(source.items()): z.write(p,name)
        z.writestr('RELEASE_STATUS.txt','Local snapshot only. Not published. Do not submit raw code to Canvas; publish to the required GitHub repository after authorization.\n')
    with zipfile.ZipFile(release) as z: assert z.testzip() is None
    verification={'date':'2026-12-10','all_requirements_complete':False,'repository_visibility_checked':'private',
      'video_count':len(videos),'video_check':'metadata and first-frame decode only this run',
      'candidate_files':len(files)+1,'source_files':len(source)+1,'archives':{p.name:{'bytes':p.stat().st_size,'sha256':sha(p),'crc_check':True} for p in [candidate,release]},
      'pending':['public GitHub release and latest code sync','all mandatory Vimeo processed video exports','strict six-method Wild video coverage','Part 3 same-protocol FID','Canvas submission'],
      'no_training_or_benchmark_rerun':True}
    (OUT/'package_verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
    print(json.dumps(verification,indent=2),flush=True)

if __name__=='__main__':main()

"""Create synchronized phone-video comparisons and unpaired diagnostics.

Metrics use decoded MP4 outputs with aspect retained and long side 256.
Adjacent LPIPS includes real scene motion and is not reference-based flicker error.
Warp MAE uses one input-derived backward flow and in-bounds pixels, without
occlusion ground truth. Neither diagnostic establishes restoration accuracy.
"""
import os
os.environ.setdefault('USE_TF','0')
import csv,argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from vsr_project.perceptual_metrics import LPIPSEvaluator

ROOT = Path('results/phone_full')
METHODS = ['bicubic','basicvsr_pp','realesrgan','full_system']
LABELS = ['Bicubic input x4','BasicVSR++','Real-ESRGAN','Complete fusion (v2)']


def panel(bgr, label, size=(640,360)):
    image = cv2.resize(bgr,size,interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size[1]+30,size[0],3),np.uint8)
    canvas[30:] = image
    font=min(.58,.58*(size[0]-20)/max(1,cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,.58,1)[0][0]))
    cv2.putText(canvas,label,(10,22),cv2.FONT_HERSHEY_SIMPLEX,font,(255,255,255),1,cv2.LINE_AA)
    return canvas


def main():
    global ROOT
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=ROOT)
    args=parser.parse_args();ROOT=args.root
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    evaluator = LPIPSEvaluator(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    summary = []
    folders = [folder for folder in sorted(ROOT.iterdir()) if folder.is_dir() and (folder/'manifest.json').exists()]
    for folder in folders:
        meta = json.loads((folder/'manifest.json').read_text())
        assert meta['complete']
        cache = folder/'review_metrics.json'
        if cache.exists():
            cached = json.loads(cache.read_text())
            if (cached['source_sha256'] == meta['source_sha256']
                    and cached.get('gate_sha256') == meta['gate_sha256']
                    and cached.get('rotation_ccw_degrees',0)==meta.get('rotation_ccw_degrees',0)
                    and cached.get('input_size')==meta['input_size']):
                summary.extend(cached['metrics'])
                print(f'{folder.name}: review already complete',flush=True)
                continue
        caps = {name:cv2.VideoCapture(str(folder/f'{name}.mp4')) for name in METHODS}
        portrait=meta['output_size'][1]>meta['output_size'][0]
        panel_size=(360,640) if portrait else (640,360)
        metric_size=(144,256) if portrait else (256,144)
        canvas_size=(panel_size[0]*2,(panel_size[1]+30)*2+40)
        original_cap=cv2.VideoCapture(meta['source'])
        original_writer=cv2.VideoWriter(str(folder/'original_vs_full.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),meta['fps'],(panel_size[0]*2,panel_size[1]+70))
        if not original_cap.isOpened() or not original_writer.isOpened():raise OSError(folder)
        writers = {}
        for mode,rate in [('comparison',meta['fps']),('comparison_slow',meta['fps']/2)]:
            writers[mode] = cv2.VideoWriter(str(folder/f'{mode}.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),rate,canvas_size)
            if not writers[mode].isOpened():
                raise OSError(mode)
        thumbnails = {name:[] for name in METHODS}
        warp = {name:[] for name in METHODS}
        previous = previous_gray = None
        yy,xx = np.mgrid[:metric_size[1],:metric_size[0]].astype(np.float32)
        frame = 0
        try:
            while True:
                decoded = {name:cap.read() for name,cap in caps.items()}
                if not any(ok for ok,image in decoded.values()):
                    break
                if not all(ok for ok,image in decoded.values()):
                    raise ValueError(f'Unequal output lengths: {folder}, frame {frame}')
                images = {name:pair[1] for name,pair in decoded.items()}
                ok,observation=original_cap.read()
                if not ok:raise ValueError('Original/output frame mismatch')
                if meta.get('rotation_ccw_degrees')==90:observation=cv2.rotate(observation,cv2.ROTATE_90_COUNTERCLOCKWISE)
                original_view=np.zeros((panel_size[1]+70,panel_size[0]*2,3),np.uint8)
                original_view[40:]=np.hstack([panel(observation,'Recorded observation (not GT)',panel_size),panel(images['full_system'],'Full system: pre-resized input',panel_size)])
                cv2.putText(original_view,f'{folder.name} | Original observation vs reconstruction',(8,27),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
                original_writer.write(original_view)
                small = {name:cv2.resize(bgr,metric_size,interpolation=cv2.INTER_AREA) for name,bgr in images.items()}
                gray = cv2.cvtColor(small['bicubic'],cv2.COLOR_BGR2GRAY)
                if previous is not None:
                    flow = cv2.calcOpticalFlowFarneback(gray,previous_gray,None,.5,3,15,3,5,1.2,0)
                    mx,my = xx+flow[...,0],yy+flow[...,1]
                    valid = (mx>=2)&(mx<metric_size[0]-2)&(my>=2)&(my<metric_size[1]-2)
                    for name in METHODS:
                        warped = cv2.remap(previous[name],mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
                        warp[name].append(float(np.abs(warped.astype(np.float32)-small[name]).mean(2)[valid].mean()/255))
                for name in METHODS:
                    thumbnails[name].append(cv2.cvtColor(small[name],cv2.COLOR_BGR2RGB))
                parts = [panel(images[name],label,panel_size) for name,label in zip(METHODS,LABELS)]
                grid = np.vstack([np.hstack(parts[:2]),np.hstack(parts[2:])])
                canvas = np.zeros((canvas_size[1],canvas_size[0],3),np.uint8)
                canvas[40:] = grid
                for mode,writer in writers.items():
                    canvas[:40] = 0
                    speed = 'normal speed' if mode=='comparison' else '0.5x speed (no interpolation)'
                    cv2.putText(canvas,f'{folder.name} | {frame+1}/{meta["frames"]} | {speed} | UNPAIRED: no HR ground truth',
                                (10,27),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),1,cv2.LINE_AA)
                    writer.write(canvas)
                previous,previous_gray = small,gray
                frame += 1
        finally:
            original_cap.release();original_writer.release()
            for cap in caps.values(): cap.release()
            for writer in writers.values(): writer.release()
        assert frame == meta['frames'],(folder,frame,meta['frames'])
        for name in METHODS:
            array = np.stack(thumbnails[name]).astype(np.float32)/255
            adjacent = evaluator.pairwise(array[1:],array[:-1],batch_size=8)
            summary.append({'clip':folder.name,'source_file':Path(meta['source']).name,'method':name,'frames':frame,
                            'seconds':meta['seconds'],'fps':meta['fps'],'adjacent_lpips_256':float(adjacent.mean()),
                            'warp_mae_256':float(np.mean(warp[name])),
                            'mean_fusion_weight':float(np.mean([x['weight'] for x in meta['coverage']])),
                            'protected_fraction':float(np.mean([x['protected'] for x in meta['coverage']])),
                            'protected_max_abs_error':max(x['protected_max_abs_error'] for x in meta['coverage'])})
        centers = [cv2.imread(str(folder/f'center_{name}.png')) for name in METHODS]
        if any(image is None for image in centers): raise OSError(folder)
        # Fixed corresponding output crop, never an independently selected view per method.
        # Locations selected from the source contact sheet before viewing predictions.
        rois = {'phone01':(480,100),'phone02':(470,180),'phone03':(580,150),
                'phone04':(480,240),'phone05':(500,220),'phone06':(480,270),
                'selfie':(420,100),'plant':(480,210),'keyboard':(430,190)}
        x,y = rois[folder.name]
        crops = [panel(im[y:y+180,x:x+320],lab,(320,180)) for im,lab in zip(centers,LABELS)]
        cv2.imwrite(str(folder/'center_crops.png'),np.hstack(crops))
        overview = np.vstack([np.hstack([panel(im,lab,panel_size) for im,lab in zip(centers[:2],LABELS[:2])]),
                              np.hstack([panel(im,lab,panel_size) for im,lab in zip(centers[2:],LABELS[2:])])])
        cv2.imwrite(str(folder/'center_comparison.png'),overview)
        # Save the actual source frame separately; it is an observation, not a target.
        original = cv2.VideoCapture(meta['source'])
        original.set(cv2.CAP_PROP_POS_FRAMES,meta['frames']//2)
        ok,image=original.read();original.release()
        if not ok:raise OSError(meta['source'])
        if meta.get('rotation_ccw_degrees')==90:image=cv2.rotate(image,cv2.ROTATE_90_COUNTERCLOCKWISE)
        cv2.imwrite(str(folder/'center_original_observation.png'),image)
        cache.write_text(json.dumps({'source_sha256':meta['source_sha256'],'gate_sha256':meta['gate_sha256'],
                                    'rotation_ccw_degrees':meta.get('rotation_ccw_degrees',0),'input_size':meta['input_size'],
                                    'metrics':summary[-4:]},indent=2))
        print(f'{folder.name}: {frame} frames reviewed',flush=True)
    with (ROOT/'unpaired_metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    # Validate every final video by decoding every frame (including diagnostic maps).
    checks=[]
    for path in sorted(path for folder in folders for path in folder.glob('*.mp4')):
        cap=cv2.VideoCapture(str(path));count=0;fps=cap.get(cv2.CAP_PROP_FPS)
        while True:
            ok,image=cap.read()
            if not ok:break
            count+=1
        cap.release()
        expected=json.loads((path.parent/'manifest.json').read_text())['frames']
        if count!=expected:raise ValueError((path,count,expected))
        checks.append({'file':str(path),'frames':count,'fps':fps,'ok':True})
    (ROOT/'decode_checks.json').write_text(json.dumps(checks,indent=2))
    print(f'COMPLETE: {len(summary)} metric rows, {len(checks)} videos decoded',flush=True)


if __name__ == '__main__':main()

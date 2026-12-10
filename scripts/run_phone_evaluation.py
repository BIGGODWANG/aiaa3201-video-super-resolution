"""Process every team-recorded phone clip, retaining all frames and source playback rates.

Unpaired protocol: bounded area resize, x4 output; no genuine HR reference.
Explicit source lists preserve aspect and may request a 90-degree CCW correction.
BasicVSR++ uses seven emitted frames with three neighboring context frames each side.
The frozen v2 gate is never fitted on these clips. Completed clips can be resumed.
"""
import os
os.environ.setdefault('USE_TF', '0')
import argparse
import hashlib
import json
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from vsr_project.basicvsr_pp import load_basicvsr_pp, infer_basicvsr_pp
from vsr_project.realesrgan import load_realesrgan, infer_realesrgan
from vsr_project.semantic_regions import SemanticRegions
from vsr_project.uncertainty_fusion import CalibratedFusion


def bounded_size(width,height,max_side=320):
    ratio=max_side/max(width,height)
    size=tuple(round(v*ratio/2)*2 for v in (width,height))
    if min(size)<64:raise ValueError('Aspect ratio too narrow for model; pad explicitly instead of stretching')
    return size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('data/wild'))
    parser.add_argument('--output', type=Path, default=Path('results/phone_full'))
    parser.add_argument('--sources',type=Path,help='Explicit JSON list of {file,id}, avoiding accidental inclusion or renumbering of older clips')
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.sources:(args.output/'sources.json').write_text(args.sources.read_text())
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pp = load_basicvsr_pp('checkpoints/basicvsr_plusplus_reds4.pth', device)
    gan = load_realesrgan('checkpoints/RealESRGAN_x4plus.pth', device)
    gate = Path('checkpoints/calibrated_risk_gate_v2.pt')
    fuser = CalibratedFusion(gate, device, SemanticRegions(device))
    gate_hash = hashlib.sha256(gate.read_bytes()).hexdigest()
    selected=[(r['id'],args.input/r['file'],r.get('rotation_ccw_degrees',0)) for r in json.loads(args.sources.read_text())] if args.sources else [(f'phone{n:02d}',p,0) for n,p in enumerate(sorted(args.input.glob('*.mp4')),1)]
    for clip_id, source, rotation in selected:
        if rotation not in (0,90):raise ValueError('Supported explicit rotations: 0 or 90 degrees CCW')
        out = args.output / clip_id
        out.mkdir(parents=True, exist_ok=True)
        if (out/'manifest.json').exists():
            prior = json.loads((out/'manifest.json').read_text())
            if (prior.get('complete') and prior.get('gate_sha256') == gate_hash and prior.get('rotation_ccw_degrees',0)==rotation
                    and prior.get('source_sha256') == hashlib.sha256(source.read_bytes()).hexdigest()):
                print(f'{out.name}: already complete', flush=True)
                continue
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise OSError(source)
        fps = cap.get(cv2.CAP_PROP_FPS)
        source_size = [int(cap.get(3)), int(cap.get(4))]
        oriented_size=source_size[::-1] if rotation==90 else source_size
        input_size=bounded_size(*oriented_size) if args.sources else (320,180)
        output_size=tuple(v*4 for v in input_size)
        frames = []
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if rotation==90:bgr=cv2.rotate(bgr,cv2.ROTATE_90_COUNTERCLOCKWISE)
            frames.append(cv2.cvtColor(cv2.resize(bgr, input_size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
        cap.release()
        if len(frames) < 2:
            raise ValueError(source)
        writers = {}
        def emit(name, rgb):
            bgr = cv2.cvtColor(np.uint8(np.clip(rgb*255+.5, 0,255)), cv2.COLOR_RGB2BGR)
            if name not in writers:
                writer = cv2.VideoWriter(str(out/f'{name}.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (bgr.shape[1], bgr.shape[0]))
                if not writer.isOpened():
                    raise OSError(name)
                writers[name] = writer
            writers[name].write(bgr)
            return bgr
        previous_lr = previous_weight = None
        records = []
        started = time.time()
        try:
            for start in range(0, len(frames), 7):
                stop = min(len(frames), start+7)
                left, right = max(0,start-3), min(len(frames),stop+3)
                context = np.stack(frames[left:right]).astype(np.float32)/255
                stable_context = infer_basicvsr_pp(pp, context, device, chunk_frames=14, overlap=0)
                lr = context[start-left:stop-left]
                stable = stable_context[start-left:stop-left]
                perceptual = infer_realesrgan(gan, lr, device, use_amp=False)
                for offset in range(stop-start):
                    index = start+offset
                    result, maps = fuser.frame(lr[offset], stable[offset], perceptual[offset], previous_lr, previous_weight)
                    images = {'bicubic':cv2.resize(lr[offset],output_size,interpolation=cv2.INTER_CUBIC),
                              'basicvsr_pp':stable[offset], 'realesrgan':perceptual[offset], 'full_system':result}
                    for name, image in images.items():
                        bgr = emit(name,image)
                        if index == len(frames)//2:
                            cv2.imwrite(str(out/f'center_{name}.png'),bgr)
                    for name in ['weight','protected','texture','probability','text','face','person']:
                        emit('map_'+name,np.repeat(maps[name][...,None],3,axis=2))
                        if index==len(frames)//2:cv2.imwrite(str(out/f'center_map_{name}.png'),np.uint8(np.clip(maps[name]*255+.5,0,255)))
                    protected = maps['protected'] > .5
                    protected_error = float(np.max(np.abs(result[protected]-stable[offset][protected]))) if protected.any() else 0.
                    records.append({'frame':index,**{k:float(maps[k].mean()) for k in ['weight','protected','texture','text','face','person']},
                                    'protected_max_abs_error':protected_error,
                                    'fusion_stable_mae':float(np.abs(result-stable[offset]).mean())})
                    previous_lr, previous_weight = lr[offset],maps['weight']
                print(f'{out.name}: {stop}/{len(frames)} frames, {time.time()-started:.1f}s',flush=True)
        finally:
            for writer in writers.values():
                writer.release()
        manifest = {'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                    'source_size':source_size,'oriented_size':oriented_size,'rotation_ccw_degrees':rotation,'input_size':list(input_size),'output_size':list(output_size),
                    'frames':len(frames),'fps':fps,'seconds':len(frames)/fps,
                    'gate_sha256':gate_hash,'context':'7 emitted frames, up to 3 context frames each side; continuous fusion state',
                    'paired_metrics':'none; original phone recordings are not genuine HR targets',
                    'protocol':'all decoded frames; area-resized input; source fps; no audio; frozen v2, no fitting',
                    'elapsed_seconds':time.time()-started,'coverage':records,'complete':True}
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
        print(f'{out.name}: COMPLETE',flush=True)


if __name__ == '__main__':
    main()

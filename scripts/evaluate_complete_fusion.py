"""Frozen-protocol held-out REDS4 clean/stress comparison with semantic/risk ablations."""
import os
os.environ.setdefault('USE_TF','0')
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from vsr_project.basicvsr import load_basicvsr,infer_basicvsr
from vsr_project.basicvsr_pp import load_basicvsr_pp,infer_basicvsr_pp
from vsr_project.realesrgan import load_realesrgan,infer_realesrgan
from vsr_project.fusion import adaptive_fusion
from vsr_project.semantic_regions import SemanticRegions
from vsr_project.uncertainty_fusion import CalibratedFusion,training_targets,feature_map
from vsr_project.perceptual_metrics import LPIPSEvaluator,compute_lpips_metrics
from vsr_project.metrics import evaluate_sequence,crop_border
from vsr_project.io import read_rgb,write_rgb,write_video


def stress(lr,rng):
    outputs=[]
    for image in lr:
        blurred=cv2.GaussianBlur(image,(0,0),.8)
        noisy=np.clip(blurred+rng.normal(0,8/255,blurred.shape),0,1)
        bgr=cv2.cvtColor(np.uint8(noisy*255+.5),cv2.COLOR_RGB2BGR)
        ok,data=cv2.imencode('.jpg',bgr,[cv2.IMWRITE_JPEG_QUALITY,70])
        if not ok:raise ValueError('JPEG failure')
        outputs.append(cv2.cvtColor(cv2.imdecode(data,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB).astype(np.float32)/255)
    return np.stack(outputs)


def csv_write(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('results/part3_complete/reds4_screening'))
    parser.add_argument('--frames-per-sequence',type=int,default=14)
    parser.add_argument('--start-frame',type=int,default=0)
    parser.add_argument('--gate-checkpoint',type=Path,default=Path('checkpoints/calibrated_risk_gate.pt'))
    parser.add_argument('--modes',nargs='+',choices=['clean','stress'],default=['clean','stress'])
    parser.add_argument('--stress-origin-frame',type=int,help='Origin of the seeded stress stream; use 14 when extending frozen held-out frames 14..27')
    parser.add_argument('--save-centers',action='store_true',help='Save lossless chunk-center observations, predictions and float maps')
    parser.add_argument('--resume',action='store_true',help='Resume completed chunks under the exact same protocol')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if not 2<=args.frames_per_sequence<=100:raise ValueError('Use 2..100 frames per sequence')
    if args.start_frame<0 or args.start_frame+args.frames_per_sequence>100:
        raise ValueError('Requested REDS4 interval must stay within frames 0..99')
    if (args.output/'rows.csv').exists() and not args.resume:raise FileExistsError('Use a new output directory or --resume')
    origin=args.start_frame if args.stress_origin_frame is None else args.stress_origin_frame
    if origin>args.start_frame or origin<0:raise ValueError('Stress origin must precede the selected interval')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');torch.set_num_threads(4);cv2.setNumThreads(2)
    pp=load_basicvsr_pp('checkpoints/basicvsr_plusplus_reds4.pth',device)
    old=load_basicvsr('checkpoints/basicvsr_reds4_20120409-0e599677.pth',device)
    gan=load_realesrgan('checkpoints/RealESRGAN_x4plus.pth',device)
    regions=SemanticRegions(device);fusion=CalibratedFusion(args.gate_checkpoint,device,regions)
    lpips=LPIPSEvaluator(device)
    gate_hash=hashlib.file_digest(args.gate_checkpoint.open('rb'),'sha256').hexdigest()
    protocol={'sequences':['000','011','015','020'],'frames_per_sequence':args.frames_per_sequence,
              'frame_selection':'N sequential frames from specified start', 'start_frame':args.start_frame, 'modes':args.modes,
              'scale':4,'color':'RGB','crop_hr_pixels':4,'source_lr':'official sharp_bicubic',
              'stress':{'blur_sigma':.8,'noise_std':8/255,'jpeg_quality':70,'seed':20261206,'stream_origin_frame':origin},
              'gate_sha256':gate_hash,'training':'Frozen supplied gate; v2 uses Night Flight and Vid4 development scenes; REDS4 GT never passed into deployed fusion',
              'risk_event':'generative expert has lower local 7x7 RGB MSE than stable expert',
              'temporal_context':'inference on seven-frame chunks, recurrent state reset per chunk',
              'efficiency':'not benchmarked; multiple models and diagnostics share a process',
              'complete':False}
    manifest=args.output/'protocol.json';rows=[];diagnostics=[];started=time.time()
    if args.resume and manifest.exists():
        previous=json.loads(manifest.read_text())
        for key in ['sequences','frames_per_sequence','start_frame','modes','scale','color','crop_hr_pixels','source_lr','stress','gate_sha256','temporal_context']:
            if previous[key]!=protocol[key]:raise ValueError(f'Resume protocol mismatch: {key}')
        if (args.output/'rows.csv').exists():rows=list(csv.DictReader((args.output/'rows.csv').open()))
        if (args.output/'diagnostics.csv').exists():diagnostics=list(csv.DictReader((args.output/'diagnostics.csv').open()))
        for row in rows:
            for key in set(row)-{'mode','sequence','method'}:row[key]=float(row[key])
            row['start_frame']=int(row['start_frame'])
        for row in diagnostics:
            for key in set(row)-{'mode','sequence'}:row[key]=float(row[key])
            row['start']=int(row['start'])
        # Two files may have been interrupted between writes: retain only complete, matched chunks.
        groups={(r['mode'],r['sequence'],r['start_frame']) for r in rows}
        done={k for k in groups if len([r for r in rows if (r['mode'],r['sequence'],r['start_frame'])==k])==8
              and any((d['mode'],d['sequence'],d['start'])==k for d in diagnostics)}
        rows=[r for r in rows if (r['mode'],r['sequence'],r['start_frame']) in done]
        diagnostics=[r for r in diagnostics if (r['mode'],r['sequence'],r['start']) in done]
    else:done=set()
    manifest.write_text(json.dumps(protocol,indent=2))
    for mode in args.modes:
        for sequence in protocol['sequences']:
            rng=np.random.default_rng(20261206+int(sequence))
            lr_paths=sorted((Path('data/REDS4/sharp_bicubic')/sequence).glob('*.png'))[args.start_frame:args.start_frame+args.frames_per_sequence]
            gt_paths=sorted((Path('data/REDS4/GT')/sequence).glob('*.png'))[args.start_frame:args.start_frame+args.frames_per_sequence]
            if len(lr_paths)!=args.frames_per_sequence or len(gt_paths)!=args.frames_per_sequence:raise ValueError('Incomplete source interval')
            if mode=='stress' and origin<args.start_frame:
                shape=read_rgb(lr_paths[0]).shape
                for _ in range(args.start_frame-origin):rng.normal(0,8/255,shape)
            # Each chunk is evaluated separately to bound memory; no cross-chunk tLPIPS pairs.
            for start in range(0,len(lr_paths),7):
                stop=min(start+7,len(lr_paths))
                if stop-start==1:
                    # One contextual preceding frame is not counted twice in metrics.
                    input_start=start-1;trim=1
                else:input_start=start;trim=0
                lr=np.stack([read_rgb(p) for p in lr_paths[input_start:stop]])
                if mode=='stress':lr=stress(lr,rng)
                chunk_key=(mode,sequence,args.start_frame+start)
                if chunk_key in done:
                    print(f'{mode}/{sequence} {start}:{stop}; resumed',flush=True);continue
                gt=np.stack([read_rgb(p) for p in gt_paths[start:stop]])
                stable=infer_basicvsr_pp(pp,lr,device)
                perceptual=infer_realesrgan(gan,lr,device,use_amp=False)
                old_stable=infer_basicvsr(old,lr,device,use_amp=False)
                predictions={'basicvsr':old_stable,'old_hybrid':adaptive_fusion(old_stable,perceptual)[0],
                             'basicvsr_pp':stable,'realesrgan':perceptual,
                             'uniform_pp_gan':.5*stable+.5*perceptual}
                full,ungated,notemporal=[],[],[];previous_lr=None;previous_weight=None
                previous_nosem=None;maps_list=[];prob_samples=[];labels_samples=[]
                for i in range(len(lr)):
                    # Semantics run once; reuse the identical maps for component ablations.
                    sem=regions(stable[i]); original_sem=fusion.semantic;fusion.semantic=lambda _,sem=sem:sem
                    new,maps=fusion.frame(lr[i],stable[i],perceptual[i],previous_lr,previous_weight)
                    nosem,nosem_maps=fusion.frame(lr[i],stable[i],perceptual[i],previous_lr,previous_nosem,semantic=False)
                    notemp,_=fusion.frame(lr[i],stable[i],perceptual[i],previous_lr,None,temporal=False)
                    fusion.semantic=original_sem
                    full.append(new);ungated.append(nosem);notemporal.append(notemp);maps_list.append(maps)
                    previous_lr=lr[i];previous_weight=maps['weight'];previous_nosem=nosem_maps['weight']
                    if i>=trim:
                        target=training_targets(stable[i],perceptual[i],gt[i-trim])[...,2]
                        prob_samples.append(maps['probability'][8:-8:8,8:-8:8].ravel())
                        labels_samples.append(target[8:-8:8,8:-8:8].ravel())
                        mask=maps['protected']>0
                        protected_error=float(np.abs(new-stable[i])[mask].max()) if mask.any() else 0.
                        if protected_error!=0:raise AssertionError('Protected-region invariant violated')
                predictions.update(learned_no_semantic=np.stack(ungated),learned_no_temporal=np.stack(notemporal),full_system=np.stack(full))
                for method,pred in predictions.items():
                    pred=pred[trim:]
                    if pred.shape!=gt.shape or not np.isfinite(pred).all():raise ValueError((method,pred.shape,gt.shape))
                    values=evaluate_sequence(pred,gt,crop=4)
                    values.update(compute_lpips_metrics(crop_border(pred,4),crop_border(gt,4),device,batch_size=2,evaluator=lpips))
                    rows.append({'mode':mode,'sequence':sequence,'start_frame':args.start_frame+start,'method':method,**values})
                probs=np.concatenate(prob_samples);labels=np.concatenate(labels_samples)
                ece=0
                for low in np.linspace(0,.9,10):
                    mask=(probs>=low)&(probs<low+.1 if low<.9 else probs<=1)
                    if mask.any():ece+=mask.mean()*abs(probs[mask].mean()-labels[mask].mean())
                used=maps_list[trim:]
                bin_values={}
                for index in range(10):
                    mask=(probs>=index/10)&(probs<(index+1)/10 if index<9 else probs<=1)
                    bin_values.update({f'bin{index}_count':int(mask.sum()),f'bin{index}_prob_sum':float(probs[mask].sum()),
                                       f'bin{index}_label_sum':float(labels[mask].sum())})
                diagnostics.append({'mode':mode,'sequence':sequence,'start':args.start_frame+start,
                    'brier':float(np.mean((probs-labels)**2)),'ece':float(ece),
                    'positive_fraction':float(labels.mean()),'mean_weight':float(np.mean([m['weight'].mean() for m in used])),
                    'texture_fraction':float(np.mean([np.mean(m['eligible']>0) for m in used])),
                    'protected_fraction':float(np.mean([m['protected'].mean() for m in used])),
                    'max_protected_change':0.,'samples':len(probs),**bin_values})
                if args.save_centers:
                    center=min(3,len(gt)-1);i=trim+center
                    out=args.output/'centers'/mode/sequence;out.mkdir(parents=True,exist_ok=True)
                    arrays={'lr':np.uint8(np.clip(lr[i]*255+.5,0,255)),'gt':np.uint8(np.clip(gt[center]*255+.5,0,255))}
                    for method in ['old_hybrid','basicvsr_pp','realesrgan','full_system']:
                        arrays[method]=np.uint8(np.clip(predictions[method][i]*255+.5,0,255))
                    for key in ['weight','probability','stable_risk','generative_risk','protected','texture','text','face','person']:
                        arrays[key]=maps_list[i][key].astype(np.float16)
                    np.savez_compressed(out/f'{args.start_frame+start+center:08d}.npz',**arrays)
                if start==0:
                    out=args.output/'demos'/mode/sequence;out.mkdir(parents=True,exist_ok=True)
                    for method in ['basicvsr','old_hybrid','basicvsr_pp','realesrgan','full_system']:
                        write_video(out/f'{method}.mp4',predictions[method][trim:],fps=24)
                        write_rgb(out/f'{method}_center.png',predictions[method][trim+min(3,len(gt)-1)])
                    for key in ['weight','probability','stable_risk','generative_risk','texture','protected','text','face']:
                        values=np.stack([m[key] for m in used])
                        if key.endswith('risk'):values=np.clip(values/.01,0,1)
                        write_video(out/f'map_{key}.mp4',np.repeat(values[...,None],3,axis=3),fps=24)
                        write_rgb(out/f'map_{key}_center.png',np.repeat(values[min(3,len(gt)-1),...,None],3,axis=2))
                    write_rgb(out/'gt_center.png',gt[min(3,len(gt)-1)])
                csv_write(args.output/'rows.csv',rows);csv_write(args.output/'diagnostics.csv',diagnostics)
                print(f'{mode}/{sequence} {start}:{stop}; elapsed {time.time()-started:.1f}s',flush=True)
    aggregate=[]
    for mode in args.modes:
        for method in sorted(set(r['method'] for r in rows)):
            selected=[r for r in rows if r['mode']==mode and r['method']==method]
            weights=np.array([r['frames'] for r in selected]);n=int(weights.sum())
            result={'mode':mode,'method':method,'frames':n}
            for key in ['psnr','ssim','lpips']:
                result[key]=float(np.average([r[key] for r in selected],weights=weights))
            # Temporal pair counts, not frame counts, weight temporal metrics.
            temporal_weights=np.maximum(weights-1,0);valid=temporal_weights>0
            result['tlpips_error']=float(np.average(np.array([r['tlpips_error'] for r in selected])[valid],weights=temporal_weights[valid]))
            aggregate.append(result)
    csv_write(args.output/'aggregate.csv',aggregate)
    protocol.update(complete=True,elapsed_seconds=time.time()-started);manifest.write_text(json.dumps(protocol,indent=2))
    print(json.dumps(aggregate,indent=2),flush=True)


if __name__=='__main__':main()

"""Evaluate frozen perceptual routing on reserved container and cross-scene Vid4 city."""
import os
os.environ.setdefault('USE_TF','0')
import csv,json,hashlib,tarfile,argparse
from pathlib import Path
import cv2,numpy as np,torch
from vsr_project.basicvsr_pp import load_basicvsr_pp,infer_basicvsr_pp
from vsr_project.realesrgan import load_realesrgan,infer_realesrgan
from vsr_project.perceptual_router import PerceptualRouter,route_sequence
from vsr_project.perceptual_metrics import LPIPSEvaluator,compute_lpips_metrics
from evaluate_complete_fusion import stress
from train_perceptual_router import y4m_frames

ROOT=Path('results/perceptual_router_v1')


def reserved_clips():
    frames=y4m_frames(Path('data/perceptual_router/container_cif.y4m'))
    for start in [0,70,140]:
        gt=np.stack(frames[start:start+7]);lr=np.stack([cv2.resize(g,(88,72),interpolation=cv2.INTER_CUBIC) for g in gt])
        yield 'container',start,lr,gt
    with tarfile.open('data/testset_Vid4_gate_development.tar.gz') as archive:
        members={m.name:m for m in archive.getmembers()}
        def decode(name):return cv2.cvtColor(cv2.imdecode(np.frombuffer(archive.extractfile(members[name]).read(),np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB).astype(np.float32)/255
        names=sorted(n for n in members if n.startswith('Vid4/BIx4/city/') and n.endswith('.png'))
        for start in [0,14]:
            lr=[];gt=[]
            for name in names[start:start+7]:
                l=decode(name);g=decode(name.replace('/BIx4/','/GT/'));y,x=(l.shape[0]-64)//2,(l.shape[1]-112)//2
                lr.append(l[y:y+64,x:x+112]);gt.append(g[y*4:(y+64)*4,x*4:(x+112)*4])
            yield 'city',start,np.stack(lr),np.stack(gt)


def shuffled_weights(weights,seed):
    n,h,w=weights.shape;ys=np.linspace(0,h,int(np.ceil(h/64))+1,dtype=int);xs=np.linspace(0,w,int(np.ceil(w/64))+1,dtype=int)
    positions=[(y0,y1,x0,x1) for y0,y1 in zip(ys[:-1],ys[1:]) for x0,x1 in zip(xs[:-1],xs[1:])]
    rng=np.random.default_rng(seed);order=np.arange(len(positions));out=np.zeros_like(weights)
    shapes={}
    for i,(y0,y1,x0,x1) in enumerate(positions):shapes.setdefault((y1-y0,x1-x0),[]).append(i)
    for indices in shapes.values():order[indices]=rng.permutation(indices)
    for i in range(n):
        values=[weights[i,y0:y1,x0:x1].mean() for y0,y1,x0,x1 in positions]
        for j,(y0,y1,x0,x1) in enumerate(positions):out[i,y0:y1,x0:x1]=values[order[j]]
        assert np.array_equal(np.sort(out[i].ravel()),np.sort(weights[i].ravel()))
    return out


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--clip-v2',action='store_true');args=parser.parse_args()
    root=Path('results/perceptual_router_clip_v2') if args.clip_v2 else ROOT
    out=root/'reserved_evaluation';out.mkdir(exist_ok=True)
    torch.set_num_threads(4);cv2.setNumThreads(2);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    payload=torch.load('checkpoints/perceptual_router_clip_v2.pt' if args.clip_v2 else 'checkpoints/perceptual_router_v1.pt',map_location='cpu',weights_only=False)
    model=PerceptualRouter().to(device);model.load_state_dict(payload['state_dict']);model.eval()
    assert not set(payload['protocol']['train_scenes']) & {'container','city'}
    pp=load_basicvsr_pp('checkpoints/basicvsr_plusplus_reds4.pth',device);gan=load_realesrgan('checkpoints/RealESRGAN_x4plus.pth',device)
    evaluator=LPIPSEvaluator(device);rng=np.random.default_rng(20261210);rows=[]
    for scene,start,clean,gt in reserved_clips():
        for mode in ['clean','stress']:
            lr=clean if mode=='clean' else stress(clean,rng)
            s=infer_basicvsr_pp(pp,lr,device);g=infer_realesrgan(gan,lr,device,use_amp=False)
            options={'clip_constant':args.clip_v2,'margin':payload['protocol']['margin']}
            multi,w=route_sequence(model,lr,s,g,device,**options)
            binary,bw=route_sequence(model,lr,s,g,device,fixed_half=True,**options)
            sw=shuffled_weights(w,20261209+start)
            predictions={'basicvsr_pp':s,'uniform50':(s+g)/2,'learned_half':binary,'learned_weights':multi,
                         'shuffled_same_weights':s+sw[...,None]*(g-s)}
            for method,pred in predictions.items():
                metrics=compute_lpips_metrics(pred[:,4:-4,4:-4],gt[:,4:-4,4:-4],device,batch_size=2,evaluator=evaluator)
                rows.append({'scene':scene,'start':start,'mode':mode,'method':method,'frames':7,'pairs':6,**metrics,
                             'mean_weight':float(w.mean()) if method=='learned_weights' else (float(bw.mean()) if method=='learned_half' else (0 if method=='basicvsr_pp' else (.5 if method=='uniform50' else float(sw.mean()))))})
            np.savez_compressed(out/f'{scene}_{start}_{mode}_weights.npz',learned=w,half=bw)
            with (out/'rows.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            print(scene,start,mode,'complete',flush=True)
    aggregate=[]
    for scene in ['all','container','city']:
        for mode in ['clean','stress']:
            for method in predictions:
                group=[r for r in rows if r['mode']==mode and r['method']==method and (scene=='all' or r['scene']==scene)]
                aggregate.append({'scene':scene,'mode':mode,'method':method,'frames':7*len(group),'temporal_pairs':6*len(group),
                                  **{k:float(np.mean([r[k] for r in group])) for k in ['lpips','tlpips_error','mean_weight']}})
    with (out/'aggregate.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(aggregate[0]));writer.writeheader();writer.writerows(aggregate)
    (out/'verification.json').write_text(json.dumps({'complete':True,'new_router_unseen_scenes':['container','city'],
        'limits':'container only one independent new video; city previously used for old gate calibration and diagnostics; no claim of broad generalization',
        'frames_total':70,'metrics_only':['LPIPS','temporal LPIPS error'],'no_tuning_on_these_results':True,
        'shuffled_control':'one fixed patch permutation per clip, same weight values over time, no temporal resampling'},indent=2))
    print(json.dumps(aggregate,indent=2),flush=True)


if __name__=='__main__':main()

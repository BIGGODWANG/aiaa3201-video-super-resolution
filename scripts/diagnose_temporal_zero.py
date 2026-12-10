"""Does Bus 0 clean have temporal opportunities missed by the independent temporal CNN?"""
import os
os.environ.setdefault('USE_TF','0')
import json,csv
from pathlib import Path
import cv2,numpy as np,torch
from train_perceptual_router import y4m_frames
from vsr_project.basicvsr_pp import load_basicvsr_pp,infer_basicvsr_pp
from vsr_project.realesrgan import load_realesrgan,infer_realesrgan
from vsr_project.perceptual_metrics import LPIPSEvaluator,compute_lpips_metrics
from vsr_project.perceptual_router import encode_patch
from vsr_project.independent_routers import SingleMetricRouter,choose


def main():
    root=Path('results/independent_routers_v1/unseen_evaluation');out=root/'bus0_temporal_diagnosis';out.mkdir(exist_ok=True)
    torch.set_num_threads(4);cv2.setNumThreads(2);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    payload=torch.load('checkpoints/independent_temporal_router_v1.pt',map_location='cpu',weights_only=False)
    model=SingleMetricRouter().to(device);model.load_state_dict(payload['state_dict']);model.eval()
    gt=np.stack(y4m_frames(Path('data/perceptual_router/bus_cif.y4m'))[:7]);lr=np.stack([cv2.resize(g,(88,72),interpolation=cv2.INTER_CUBIC) for g in gt])
    pp=load_basicvsr_pp('checkpoints/basicvsr_plusplus_reds4.pth',device);gan=load_realesrgan('checkpoints/RealESRGAN_x4plus.pth',device)
    s=infer_basicvsr_pp(pp,lr,device);g=infer_realesrgan(gan,lr,device,use_amp=False);e=LPIPSEvaluator(device)
    h,w=gt.shape[1:3];up=np.stack([cv2.resize(x,(w,h)) for x in lr]);ys=np.linspace(0,h,6,dtype=int);xs=np.linspace(0,w,7,dtype=int)
    positions=[(y0,y1,x0,x1) for y0,y1 in zip(ys[:-1],ys[1:]) for x0,x1 in zip(xs[:-1],xs[1:])]
    predictions=[]
    for t in range(1,7):
        inputs=[]
        for y0,y1,x0,x1 in positions:
            cut=lambda im:im[y0:y1,x0:x1]
            inputs.append(encode_patch(*[cut(im) for im in [up[t],up[t-1],s[t],g[t],s[t-1],g[t-1]]],np.zeros((y1-y0,x1-x0),np.float32)))
        with torch.inference_mode():predictions.append(model(torch.from_numpy(np.stack(inputs)).to(device).float()/255).cpu().numpy())
    predicted=np.mean(predictions,axis=0);selected=choose(predicted);rows=[]
    for index,(y0,y1,x0,x1) in enumerate(positions):
        y0=max(4,y0);y1=min(h-4,y1);x0=max(4,x0);x1=min(w-4,x1)
        a,b,t=[arr[:,y0:y1,x0:x1] for arr in [s,g,gt]]
        gt_change=e.pairwise(t[1:],t[:-1]);errors=[]
        for weight in [0,.5,1]:
            f=a+weight*(b-a);errors.append(float(np.abs(e.pairwise(f[1:],f[:-1])-gt_change).mean()))
        best=int(np.argmin(errors));improvement=errors[0]-min(errors)
        rows.append({'patch':index,'network_weight':[0,.5,1][selected[index]],'oracle_weight':[0,.5,1][best],
                     'error_w0':errors[0],'error_w05':errors[1],'error_w1':errors[2],
                     'best_absolute_gain':improvement,'predicted_gain_w05':float(predicted[index,1]),'predicted_gain_w1':float(predicted[index,2])})
    full={}
    for weight in [0,.5,1]:
        f=s+weight*(g-s);full[str(weight)]=compute_lpips_metrics(f[:,4:-4,4:-4],gt[:,4:-4,4:-4],device,batch_size=2,evaluator=e)
    result={'scene':'bus','start':0,'mode':'clean','patches':30,'network_nonzero_patches':int((selected>0).sum()),
            'oracle_nonzero_patches':sum(r['oracle_weight']>0 for r in rows),
            'oracle_gain_over_1e4_patches':sum(r['best_absolute_gain']>1e-4 for r in rows),
            'half_improves_patches':sum(r['error_w05']<r['error_w0']-1e-4 for r in rows),
            'full_frames_fixed_weight_metrics':full,'no_training_performed':True,
            'limits':'one seven-frame clip; patch oracle is not a deployable output; temporal metric is reference change error, not pure flicker'}
    with (out/'patches.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()

"""LPIPS-only four-training-crop fit, enforcing high-vs-low separation within each crop."""
import os
os.environ.setdefault('USE_TF','0');os.environ.setdefault('MPLCONFIGDIR','tmp/matplotlib')
import argparse
from pathlib import Path
import numpy as np,torch,cv2
from torch.nn import functional as F
from vsr_project.direct_weight_router import DirectWeightRouter,reference_weights,predict_direct
from vsr_project.focused_weight_router import focused_loss,reference_separation_loss
from train_dense_reds import read_sample,write_json,sha

OUT=Path('results/lpips_contrast_pilot_v3')
FILES=['train_001_0.npz','train_009_0.npz','train_019_0.npz','train_174_1.npz']


def contrast_loss(pred,target):
    return focused_loss(pred,target)+.5*reference_separation_loss(pred,target)


def fit_stats(pred,target):
    p=pred[4:-4,4:-4];y=target[4:-4,4:-4];hi=y>=.7;lo=y<=.1
    return {'mae':float(np.abs(p-y).mean()),'high_recall':float((p[hi]>=.5).mean()) if hi.any() else None,
        'low_false_high':float((p[lo]>=.5).mean()) if lo.any() else None,
        'separation':float(p[hi].mean()-p[lo].mean()) if hi.any() and lo.any() else None,
        'pred_mean':float(p.mean()),'target_mean':float(y.mean())}


def render(samples,maps):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.unicode_minus':False})
    fig,axes=plt.subplots(4,3,figsize=(11,13))
    for i,(sample,pred) in enumerate(zip(samples,maps)):
        for ax,image,label in zip(axes[i],[sample['gt'][3],reference_weights(sample['scores'],0),np.rint(pred*10)/10],
                                 ['GT参考帧','LPIPS参考权重','四样本对比监督预测（十分位）']):
            if image.ndim==3:ax.imshow(image)
            else:drawn=ax.imshow(image,vmin=0,vmax=1,cmap='Blues',interpolation='nearest')
            ax.set_title(str(sample['scene'])+'｜'+label,fontsize=10);ax.axis('off')
    fig.colorbar(drawn,ax=list(axes.flat),fraction=.02)
    fig.suptitle('只检查4个已训练裁剪的拟合能力｜不是验证或泛化成绩\n原始全图保留；外圈4像素不参与损失/统计，边框不算学到的细节')
    fig.savefig(OUT/'four_training_fits.png',dpi=140);plt.close(fig)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--steps',type=int,default=600);args=parser.parse_args()
    torch.set_num_threads(4);cv2.setNumThreads(2);device=torch.device('cuda');OUT.mkdir(exist_ok=True)
    if (OUT/'summary.json').exists():raise FileExistsError('Preserve previous pilot')
    samples=[read_sample(Path('results/dense_reds_v1/cache')/f) for f in FILES]
    targets=[reference_weights(s['scores'],0) for s in samples]
    protocol={'training_samples':FILES,'selection':'fixed001/009 plus low-target019 and high-target174; no validation used',
        'steps':args.steps,'effective_batch':'four complete clips by gradient accumulation; each contains six adjacent pairs',
        'loss':'focused v2 reference loss + .5*relu(.5-(mean_pred_on_target>=.7 - mean_pred_on_target<=.1))',
        'purpose':'memorization/fit diagnosis only, not a validation-selected deployable model','temporal_work_paused':True,
        'initialization':'fresh random seed20261230, no pilot/validation/test checkpoint transfer',
        'pass':'every crop MAE<.14, high recall>=.75 if present, low false-high<=.15 if present'}
    write_json(OUT/'protocol.json',protocol)
    torch.manual_seed(20261230);model=DirectWeightRouter().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0001)
    history=[];passed=False
    for step in range(1,args.steps+1):
        model.train();optimizer.zero_grad();losses=[]
        for sample,target in zip(samples,targets):
            x=torch.as_tensor(sample['inputs'],device=device);y=torch.as_tensor(target,device=device)
            pred=model(x)[:,0].mean(0);loss=contrast_loss(pred,y)/len(samples)
            loss.backward();losses.append(float(loss.detach())*len(samples))
        torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step()
        if step%100==0 or step==args.steps:
            model.eval();maps=[predict_direct(model,s['inputs'],device,quantize=False) for s in samples]
            values=[fit_stats(p,t) for p,t in zip(maps,targets)]
            passed=all(v['mae']<.14 and (v['high_recall'] is None or v['high_recall']>=.75)
                and (v['low_false_high'] is None or v['low_false_high']<=.15) for v in values)
            history.append({'step':step,'mean_loss':float(np.mean(losses)),'per_sample':values,'passes':passed})
            torch.save({'state_dict':model.state_dict(),'step':step,'protocol':protocol},OUT/f'lpips_step{step}.pt')
            write_json(OUT/'history.json',history);render(samples,maps)
            print('four-crop fit',step,values,'passes',passed,flush=True)
            if passed:break
    np.savez_compressed(OUT/'final_weights.npz',**{f'{str(s["scene"])}_continuous':p for s,p in zip(samples,maps)})
    write_json(OUT/'summary.json',{'passes':passed,'last_step':step,'per_sample':values,
        'scope':'four seen training crops only; no generalization or actual fusion gain claim; no automatic large training if failed'})


if __name__=='__main__':main()

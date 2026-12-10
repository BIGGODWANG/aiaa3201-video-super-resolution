"""LPIPS-only audit of selected v1/v2 checkpoints on every cached training crop."""
import os
os.environ.setdefault('USE_TF','0')
import csv,json,argparse
from pathlib import Path
import numpy as np,torch,cv2
from train_dense_reds import read_sample,write_json
from vsr_project.direct_weight_router import DirectWeightRouter,reference_weights,predict_direct

OUT=Path('results/lpips_training_diagnosis')


def main():
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group()
    group.add_argument('--v3',action='store_true');group.add_argument('--high-reference-only',action='store_true');args=parser.parse_args()
    out=OUT/'high_reference_only' if args.high_reference_only else (OUT/'v3' if args.v3 else OUT)
    torch.set_num_threads(4);cv2.setNumThreads(2);device=torch.device('cuda');out.mkdir(parents=True,exist_ok=True)
    rows=[];summaries={}
    models=([('contrast_v3_selected','checkpoints/lpips_contrast_reds_v3.pt'),('contrast_v3_last','results/lpips_contrast_reds_v3/last.pt')] if args.v3
        else [('direct_v1','checkpoints/direct_weight_reds_lpips_v1.pt'),('focused_v2','checkpoints/focused_weight_reds_lpips_v2.pt')])
    if args.high_reference_only:
        models=[('high_only_selected','checkpoints/lpips_high_reference_only.pt'),('high_only_matched800','results/lpips_high_reference_only/checkpoints/step800.pt'),('high_only_last','results/lpips_high_reference_only/last.pt')]
        if torch.load(models[0][1],map_location='cpu',weights_only=False)['selected_step']==800:
            models.pop(1)  # selected model already is the matched-step control
    for version,path in models:
        model=DirectWeightRouter().to(device);payload=torch.load(path,map_location=device,weights_only=False)
        model.load_state_dict(payload['state_dict']);model.eval()
        for split in ['train','validation']:
            for file in sorted(Path('results/dense_reds_v1/cache').glob(split+'_*.npz')):
                sample=read_sample(file);pred=predict_direct(model,sample['inputs'],device,quantize=False)[4:-4,4:-4]
                target=reference_weights(sample['scores'],0)[4:-4,4:-4];high=target>=.7;low=target<=.1
                rows.append({'version':version,'split':split,'sample':file.stem,'selected_step':payload['selected_step'],
                    'mae':float(np.abs(pred-target).mean()),'pred_mean':float(pred.mean()),'target_mean':float(target.mean()),
                    'pred_std':float(pred.std()),'target_std':float(target.std()),
                    'high_recall':float((pred[high]>=.5).mean()) if high.any() else None,
                    'low_false_high':float((pred[low]>=.5).mean()) if low.any() else None,
                    'high_pixels':int(high.sum()),'high_hits':int((pred[high]>=.5).sum()),'low_pixels':int(low.sum()),'low_false_count':int((pred[low]>=.5).sum())})
            group=[r for r in rows if r['version']==version and r['split']==split]
            summaries[version+'_'+split]={key:float(np.mean([r[key] for r in group if r[key] is not None]))
                for key in ['mae','pred_mean','target_mean','pred_std','target_std','high_recall','low_false_high']}
            summaries[version+'_'+split].update(high_recall_pooled=sum(r['high_hits'] for r in group)/sum(r['high_pixels'] for r in group),low_false_high_pooled=sum(r['low_false_count'] for r in group)/sum(r['low_pixels'] for r in group))
            print(version,split,summaries[version+'_'+split],flush=True)
    with (out/'samples.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write_json(out/'summary.json',{'scope':('high-weight-only selected/matched800/final' if args.high_reference_only else ('selected versus final v3 checkpoints' if args.v3 else 'selected checkpoints only, not final optimizer states'))+'; all72 training and six validation crops; high/low rates are per-crop averages unless marked pooled','metrics':summaries})


if __name__=='__main__':main()

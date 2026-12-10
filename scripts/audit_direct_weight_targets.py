"""Check actual composites from reference weight maps; GT oracle diagnostic only."""
import os
os.environ.setdefault('USE_TF','0')
import csv,json
from pathlib import Path
import cv2,numpy as np,torch
from train_dense_reds import read_sample,metric_values,write_json
from vsr_project.direct_weight_router import reference_weights
from vsr_project.perceptual_metrics import LPIPSEvaluator
from vsr_project.metrics import evaluate_sequence


def main():
    torch.set_num_threads(4);cv2.setNumThreads(2);device=torch.device('cuda')
    root=Path('results/direct_weight_reds_v1');rows=[];evaluator=LPIPSEvaluator(device)
    for path in sorted(Path('results/dense_reds_v1/cache').glob('validation_*.npz')):
        s=read_sample(path);a,b=[reference_weights(s['scores'],i) for i in [0,1]]
        for name,w in [('oracle_lpips',a),('oracle_temporal',b),('oracle_mean',(a+b)/2)]:
            pred=s['stable']+w[None,...,None]*(s['generated']-s['stable'])
            values=evaluate_sequence(pred,s['gt'],crop=4);values.update(metric_values(pred,s['gt'],evaluator,device))
            rows.append({'scene':str(s['scene']),'method':name,
                **{k:values[k] for k in ['psnr','ssim','lpips','tlpips_error']}})
    with (root/'reference_composites.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary={name:{k:float(np.mean([r[k] for r in rows if r['method']==name]))
        for k in ['psnr','ssim','lpips','tlpips_error']} for name in ['oracle_lpips','oracle_temporal','oracle_mean']}
    write_json(root/'reference_composites.json',{'scope':'GT-assisted validation reference maps recomposited; diagnostic, not deployable or global optimum',
        'metrics':summary})
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()

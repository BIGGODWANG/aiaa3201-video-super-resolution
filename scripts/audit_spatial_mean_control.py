"""Remove only spatial weight variation while retaining each clip's mean weight."""
import os
os.environ.setdefault('USE_TF','0')
import argparse,csv
from pathlib import Path
import cv2,numpy as np,torch
from train_dense_reds import read_sample,metric_values,write_json
from vsr_project.perceptual_metrics import LPIPSEvaluator
from vsr_project.metrics import evaluate_sequence


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',default='results/lpips_high_reference_only');args=parser.parse_args()
    root=Path(args.root);torch.set_num_threads(4);cv2.setNumThreads(2);device=torch.device('cuda')
    evaluator=LPIPSEvaluator(device);rows=[]
    for path in sorted(Path('results/dense_reds_v1/cache').glob('validation_*.npz')):
        sample=read_sample(path);scene=str(sample['scene'])
        with np.load(root/'validation'/f'{scene}_weights.npz') as d:weight=float(d['lpips'].mean())
        pred=sample['stable']+weight*(sample['generated']-sample['stable'])
        values=evaluate_sequence(pred,sample['gt'],crop=4);values.update(metric_values(pred,sample['gt'],evaluator,device))
        rows.append({'scene':scene,'method':'same_mean_constant','weight':weight,
            **{k:values[k] for k in ['psnr','ssim','lpips','tlpips_error']}})
    with (root/'same_mean_control.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    aggregate={k:float(np.mean([r[k] for r in rows])) for k in ['psnr','ssim','lpips','tlpips_error']}
    write_json(root/'same_mean_control.json',{'scope':'six validation crops only; inference diagnostic, no training, mean computed without GT; constant left unrounded to exactly preserve mean',
        'metrics':aggregate})
    print(aggregate)


if __name__=='__main__':main()

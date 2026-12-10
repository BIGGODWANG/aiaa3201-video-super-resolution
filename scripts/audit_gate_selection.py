"""Retrospective frozen-gate pixel audit on REDS4 held-out frames 14..27; no tuning."""
import os
os.environ.setdefault('USE_TF', '0')
import csv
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
from vsr_project.perceptual_metrics import LPIPSEvaluator, compute_lpips_metrics
from vsr_project.io import read_rgb
from evaluate_complete_fusion import stress


def write_csv(path, rows):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def pixel_statistics(stable, generative, fused, target, weight, protected):
    s, g, f, t = [a[4:-4, 4:-4].astype(np.float64) for a in [stable, generative, fused, target]]
    w, protected = weight[4:-4, 4:-4], protected[4:-4, 4:-4] > 0
    before, after = [np.mean((a-t)**2, -1) for a in [s, f]]
    delta = before-after
    toward = np.mean((g-s)*(t-s), -1) > 1e-12
    quantized_changed = np.any(np.round(s*255) != np.round(f*255), -1)
    masks = {'all': np.ones(w.shape, bool), 'weight_positive': w > 0,
             'weight_at_least_1_255': w >= 1/255, 'weight_at_least_0_01': w >= .01,
             'changed_8bit': quantized_changed, 'protected': protected}
    output = []
    for scope, mask in masks.items():
        good, bad, tied = mask & (delta > 1e-12), mask & (delta < -1e-12), mask & (np.abs(delta) <= 1e-12)
        assert int(good.sum()+bad.sum()+tied.sum()) == int(mask.sum())
        gain, loss = float(delta[good].sum()), float(-delta[bad].sum())
        output.append({'scope': scope, 'total_pixels': w.size, 'selected_pixels': int(mask.sum()),
                       'improved_pixels': int(good.sum()), 'worsened_pixels': int(bad.sum()),
                       'neutral_pixels': int(tied.sum()), 'gain_sum': gain, 'loss_sum': loss,
                       'net_gain_sum': gain-loss, 'baseline_error_sum': float(before[mask].sum()),
                       'output_error_sum': float(after[mask].sum()),
                       'wrong_direction_pixels': int((mask & ~toward).sum()),
                       'overshot_and_worse_pixels': int((bad & toward).sum()),
                       'weight_sum': float(w[mask].astype(np.float64).sum()),
                       'changed_8bit_pixels': int((mask & quantized_changed).sum())})
    assert not np.any(f[protected] != s[protected])
    assert abs(output[0]['net_gain_sum']-float(delta.sum())) < 1e-6
    return output, before.mean(), after.mean()


def main():
    out = Path('results/part3_complete/gate_audit_heldout56')
    out.mkdir(parents=True, exist_ok=True)
    if (out/'verification.json').exists():
        raise FileExistsError('Audit already completed.')
    sha = lambda p: hashlib.file_digest(p.open('rb'), 'sha256').hexdigest()
    original = Path('results/part3_complete/reds4_heldout344_v2')
    inherited = json.loads((original/'protocol.json').read_text())
    gate = Path('checkpoints/calibrated_risk_gate_v2.pt')
    assert sha(gate) == inherited['gate_sha256']
    assets = inherited['asset_checks']
    for asset in assets:
        assert sha(Path('checkpoints')/asset['file']) == asset['sha256']
    protocol = {'scope': 'retrospective audit of existing held-out data, not untouched validation or tuning',
                'sequences': ['000', '011', '015', '020'], 'frames': [14, 28],
                'frames_per_condition': 56, 'conditions': ['clean', 'stress'],
                'metric_border': 4, 'pixel_improvement_tolerance': 1e-12,
                'selection_scopes': ['w>0', 'w>=1/255', 'w>=0.01', 'changed after 8bit rounding'],
                'stress': inherited['stress'], 'gate_sha256': sha(gate),
                'source_rows_sha256': sha(original/'rows.csv'),
                'source_aggregate_sha256': sha(original/'aggregate.csv'),
                'context': 'seven frames, reset fusion/temporal state each block, float32 expert inference',
                'gt_use': 'scoring after frozen deployed prediction only; never fed to gate',
                'not_trained': True}
    (out/'protocol.json').write_text(json.dumps(protocol, indent=2))
    with (original/'rows.csv').open() as stream:
        references = {(r['mode'], r['sequence'], int(r['start_frame']), r['method']): r for r in csv.DictReader(stream)}
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pp = load_basicvsr_pp('checkpoints/basicvsr_plusplus_reds4.pth', device)
    gan = load_realesrgan('checkpoints/RealESRGAN_x4plus.pth', device)
    semantic = SemanticRegions(device)
    fusion = CalibratedFusion(gate, device, semantic)
    lpips = LPIPSEvaluator(device)
    pixel_rows, frame_rows, metric_rows = [], [], []
    started = time.time()
    for mode in protocol['conditions']:
        for seq in protocol['sequences']:
            rng = np.random.default_rng(20261206+int(seq))
            low_paths = sorted((Path('data/REDS4/sharp_bicubic')/seq).glob('*.png'))
            high_paths = sorted((Path('data/REDS4/GT')/seq).glob('*.png'))
            for start in [14, 21]:
                low = np.stack([read_rgb(p) for p in low_paths[start:start+7]])
                target = np.stack([read_rgb(p) for p in high_paths[start:start+7]])
                if mode == 'stress': low = stress(low, rng)
                stable = infer_basicvsr_pp(pp, low, device)
                generated = infer_realesrgan(gan, low, device, use_amp=False)
                full = []
                previous_lr, previous_weight = None, None
                for i in range(7):
                    fused, maps = fusion.frame(low[i], stable[i], generated[i], previous_lr, previous_weight)
                    previous_lr, previous_weight = low[i], maps['weight']
                    full.append(fused)
                    stats, before, after = pixel_statistics(stable[i], generated[i], fused, target[i], maps['weight'], maps['protected'])
                    pixel_rows.extend({'mode': mode, 'sequence': seq, 'frame': start+i, **r} for r in stats)
                    frame_rows.append({'mode': mode, 'sequence': seq, 'frame': start+i,
                                       'basicvsr_pp_mse': float(before), 'full_mse': float(after),
                                       'basicvsr_pp_psnr': float(-10*np.log10(before)),
                                       'full_psnr': float(-10*np.log10(after))})
                    if i == 3:
                        # Fixed center frames; the map is explanatory, not selected by effect size.
                        local = out/'centers'/mode/seq
                        local.mkdir(parents=True, exist_ok=True)
                        color = np.full((*maps['weight'].shape,3), 210, np.uint8)
                        a = np.mean((stable[i].astype(np.float64)-target[i])**2,-1)
                        b = np.mean((fused.astype(np.float64)-target[i])**2,-1)
                        active = maps['weight'] > 0
                        color[active & (a-b > 1e-12)] = [70,170,70]
                        color[active & (a-b < -1e-12)] = [210,65,65]
                        color[active & (np.abs(a-b) <= 1e-12)] = [235,190,70]
                        cv2.imwrite(str(local/f'{start+i:08d}_selection.png'), cv2.cvtColor(color,cv2.COLOR_RGB2BGR))
                full = np.stack(full)
                for method, frames in [('basicvsr_pp',stable),('full_system',full)]:
                    pred, gt = frames[:,4:-4,4:-4], target[:,4:-4,4:-4]
                    values = compute_lpips_metrics(pred,gt,device,batch_size=2,evaluator=lpips)
                    psnr = float(np.mean([-10*np.log10(np.mean((p.astype(np.float64)-t)**2)) for p,t in zip(pred,gt)]))
                    ref = references[mode,seq,start,method]
                    errors = {'psnr': abs(psnr-float(ref['psnr'])),
                              'lpips': abs(values['lpips']-float(ref['lpips'])),
                              'tlpips_error': abs(values['tlpips_error']-float(ref['tlpips_error']))}
                    assert errors['psnr'] < .001 and errors['lpips'] < 1e-4 and errors['tlpips_error'] < 1e-4, errors
                    metric_rows.append({'mode':mode,'sequence':seq,'start_frame':start,'method':method,
                                        'frames':7,'temporal_pairs':6,'psnr':psnr,**values,
                                        **{'reproduction_'+k+'_error':v for k,v in errors.items()}})
                write_csv(out/'pixel_rows.csv',pixel_rows)
                write_csv(out/'frame_rows.csv',frame_rows)
                write_csv(out/'metrics.csv',metric_rows)
                print(f'{mode}/{seq}/{start}: {len(frame_rows)}/112 frames; elapsed {time.time()-started:.1f}s',flush=True)
    summaries = []
    for mode in protocol['conditions']:
        for seq in ['all',*protocol['sequences']]:
            for scope in sorted({r['scope'] for r in pixel_rows}):
                subset = [r for r in pixel_rows if r['mode']==mode and r['scope']==scope and (seq=='all' or r['sequence']==seq)]
                result = {'mode':mode,'sequence':seq,'scope':scope,'frames':len(subset)}
                for key in subset[0]:
                    if key not in ['mode','sequence','frame','scope']:
                        result[key] = sum(r[key] for r in subset)
                n = result['selected_pixels']
                result['coverage_percent'] = 100*n/result['total_pixels']
                for key in ['improved','worsened','neutral']:
                    result[key+'_percent_selected'] = 100*result[key+'_pixels']/n if n else None
                result['gain_loss_ratio'] = result['gain_sum']/result['loss_sum'] if result['loss_sum'] else None
                result['baseline_mse'] = result['baseline_error_sum']/n if n else None
                result['output_mse'] = result['output_error_sum']/n if n else None
                summaries.append(result)
    write_csv(out/'selection_summary.csv',summaries)
    aggregate=[]
    for mode in protocol['conditions']:
        for method in ['basicvsr_pp','full_system']:
            group=[r for r in metric_rows if r['mode']==mode and r['method']==method]
            aggregate.append({'mode':mode,'method':method,'frames':56,'temporal_pairs':48,
                              **{k:float(np.mean([r[k] for r in group])) for k in ['psnr','lpips','tlpips_error']}})
    write_csv(out/'aggregate.csv',aggregate)
    checks = {'complete':True,'frames':len(frame_rows),'metric_blocks':len(metric_rows),
              'gate_hash_unchanged':sha(gate)==protocol['gate_sha256'],
              'existing_test_metric_reproduction_passed':True,'pixel_partition_and_error_accounting_passed':True,
              'protected_pixels_exact':True,'training_performed':False,'elapsed_seconds':time.time()-started}
    (out/'verification.json').write_text(json.dumps(checks,indent=2))
    print(json.dumps(checks),flush=True)


if __name__=='__main__':main()

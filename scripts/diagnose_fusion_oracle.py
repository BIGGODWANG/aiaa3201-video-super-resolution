"""Development-only expert-complementarity diagnostic. GT oracles are not deployable."""
import os
os.environ.setdefault('USE_TF', '0')
import csv
import hashlib
import json
import tarfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from vsr_project.basicvsr_pp import load_basicvsr_pp, infer_basicvsr_pp
from vsr_project.realesrgan import load_realesrgan, infer_realesrgan
from vsr_project.semantic_regions import SemanticRegions
from vsr_project.uncertainty_fusion import CalibratedFusion, mean_filter
from vsr_project.perceptual_metrics import LPIPSEvaluator
from evaluate_complete_fusion import stress


def oracle_weights(stable, generative, target, window=1):
    """One scalar per RGB pixel, shared across channels; box-window LS if window=7."""
    delta = generative.astype(np.float64) - stable
    residual = stable.astype(np.float64) - target
    cross = np.mean(residual * delta, axis=-1)
    norm = np.mean(delta * delta, axis=-1)
    if window > 1:
        cross = mean_filter(cross, window)
        norm = mean_filter(norm, window)
    alpha = np.divide(-cross, norm, out=np.zeros_like(cross), where=norm > 1e-20)
    return np.clip(alpha, 0, 1).astype(np.float32)


def mix(stable, generative, weight):
    return stable + weight[..., None] * (generative - stable)


def self_check():
    # A worse standalone expert can still exactly cancel the stronger expert's error.
    a = np.full((2, 2, 3), .3, np.float32)
    b = np.full_like(a, .6)
    gt = np.full_like(a, .4)
    assert np.allclose(oracle_weights(a, b, gt), 1 / 3)
    assert np.allclose(mix(a, b, oracle_weights(a, b, gt)), gt)
    # Check the analytic RGB solution against a dense numerical weight search.
    rng = np.random.default_rng(20261209)
    a, b, gt = [rng.random((5, 6, 3)).astype(np.float32) for _ in range(3)]
    w = oracle_weights(a, b, gt)
    exact = np.mean((mix(a, b, w) - gt) ** 2, axis=-1)
    grid = np.min(np.stack([np.mean((mix(a, b, np.full(w.shape, q)) - gt) ** 2,
                                   axis=-1) for q in np.linspace(0, 1, 1001)]), axis=0)
    assert np.all(exact <= grid + 1e-7)
    assert np.isfinite(oracle_weights(a, a, gt)).all()


def csv_save(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    self_check()
    out = Path('results/part3_complete/oracle_development')
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'protocol.json').exists():
        raise FileExistsError('Diagnostic already started; inspect its outputs before rerunning.')
    checkpoint = Path('checkpoints/calibrated_risk_gate_v2.pt')
    archive_path = Path('data/testset_Vid4_gate_development.tar.gz')
    sha = lambda p: hashlib.file_digest(p.open('rb'), 'sha256').hexdigest()
    protocol = {
        'purpose': 'development-only diagnosis, not new held-out performance or tuning',
        'scenes': {'calendar': 'gate training', 'foliage': 'gate training',
                   'walk': 'gate training', 'city': 'gate calibration'},
        'clip_starts': [0, 14], 'frames_per_clip': 7, 'conditions': ['clean', 'stress'],
        'frames': 112, 'lr_crop': [112, 64], 'hr_crop': [448, 256], 'metric_border': 4,
        'stress': {'sigma': .8, 'noise': 8 / 255, 'jpeg': 70, 'seed': 20261209},
        'checkpoint_sha256': sha(checkpoint), 'archive_sha256': sha(archive_path),
        'expert_sha256': {p: sha(Path('checkpoints') / p) for p in
                          ['basicvsr_plusplus_reds4.pth', 'RealESRGAN_x4plus.pth']},
        'oracle': 'GT used only for nondeployable diagnostics; scalar weight shared by RGB channels',
        'local_oracle': '7x7 local MSE target; not a global optimum after overlapping windows',
        'lpips': 'evaluated only; MSE oracles do not optimize LPIPS',
        'temporal': 'actual full system weight state continuous within each 7-frame clip, reset between clips',
        'limitations': 'small center crops from development scenes; calibration is not independent test; no TecoGAN diagnosis',
    }
    (out / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pp = load_basicvsr_pp('checkpoints/basicvsr_plusplus_reds4.pth', device)
    gan = load_realesrgan('checkpoints/RealESRGAN_x4plus.pth', device)
    semantics = SemanticRegions(device)
    fuser = CalibratedFusion(checkpoint, device, semantics)
    evaluator = LPIPSEvaluator(device)
    rng = np.random.default_rng(20261209)
    rows, diagnostics = [], []
    started = time.time()
    with tarfile.open(archive_path) as archive:
        members = {m.name: m for m in archive.getmembers()}
        def decode(name):
            image = cv2.imdecode(np.frombuffer(archive.extractfile(members[name]).read(), np.uint8), cv2.IMREAD_COLOR)
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        for scene in protocol['scenes']:
            names = sorted(n for n in members if n.startswith('Vid4/BIx4/' + scene + '/') and n.endswith('.png'))
            for start in protocol['clip_starts']:
                lr, gt = [], []
                for name in names[start:start + 7]:
                    low = decode(name)
                    high = decode(name.replace('/BIx4/', '/GT/'))
                    y, x = (low.shape[0] - 64) // 2, (low.shape[1] - 112) // 2
                    lr.append(low[y:y + 64, x:x + 112])
                    gt.append(high[y * 4:(y + 64) * 4, x * 4:(x + 112) * 4])
                lr, gt = np.stack(lr), np.stack(gt)
                for condition in protocol['conditions']:
                    inputs = lr if condition == 'clean' else stress(lr, rng)
                    stable = infer_basicvsr_pp(pp, inputs, device)
                    generated = infer_realesrgan(gan, inputs, device, use_amp=False)
                    outputs = {'basicvsr_pp': stable, 'realesrgan': generated,
                               'mean50': (stable + generated) / 2}
                    names_extra = ['oracle_select', 'oracle_blend', 'oracle_local7',
                                   'oracle_local7_expert_better', 'oracle_blend_allowed',
                                   'learned_gate_only', 'full_system']
                    outputs.update({n: [] for n in names_extra})
                    previous_weight = None
                    for i, (s, g, target) in enumerate(zip(stable, generated, gt)):
                        es, eg = np.mean((s - target) ** 2, -1), np.mean((g - target) ** 2, -1)
                        better = eg < es
                        local_better = mean_filter(eg) < mean_filter(es)
                        alpha = oracle_weights(s, g, target)
                        local = oracle_weights(s, g, target, 7)
                        maps = semantics(s)
                        # Avoid repeating segmentation for the same frame in each ablation.
                        fuser.semantic = lambda image, maps=maps: maps
                        prev = None if i == 0 else inputs[i - 1]
                        full, actual_maps = fuser.frame(inputs[i], s, g, prev, previous_weight)
                        previous_weight = actual_maps['weight']
                        gate, gate_maps = fuser.frame(inputs[i], s, g, prev, semantic=False, temporal=False)
                        outputs['oracle_select'].append(np.where(better[..., None], g, s))
                        outputs['oracle_blend'].append(mix(s, g, alpha))
                        outputs['oracle_local7'].append(mix(s, g, local))
                        outputs['oracle_local7_expert_better'].append(mix(s, g, local * local_better))
                        outputs['oracle_blend_allowed'].append(mix(s, g, alpha * (maps['eligible'] > 0)))
                        outputs['learned_gate_only'].append(gate)
                        outputs['full_system'].append(full)
                        crop = lambda arr: arr[4:-4, 4:-4]
                        improvement = np.maximum(0, es - np.mean((outputs['oracle_blend'][-1] - target) ** 2, -1))
                        diagnostics.append({
                            'scene': scene, 'condition': condition, 'start': start, 'frame': i,
                            'expert_better_fraction': float(crop(better).mean()),
                            'local_expert_better_fraction': float(crop(local_better).mean()),
                            'mix_helps_despite_expert_worse_fraction': float(crop((~better) & (improvement > 1e-10)).mean()),
                            'mse_gain_from_expert_worse': float(crop(improvement * (~better)).mean()),
                            'oracle_total_mse_gain': float(crop(improvement).mean()),
                            'oracle_gain_where_probability_blocked': float(crop(improvement * (gate_maps['probability'] <= .5)).mean()),
                            'eligible_fraction': float(crop(maps['eligible'] > 0).mean()),
                            'protected_fraction': float(crop(maps['protected']).mean()),
                            'actual_mean_weight': float(crop(actual_maps['weight']).mean()),
                        })
                    for method, frames in outputs.items():
                        frames = np.asarray(frames, dtype=np.float32)
                        pred, target = frames[:, 4:-4, 4:-4], gt[:, 4:-4, 4:-4]
                        mse = np.mean((pred.astype(np.float64) - target) ** 2, axis=(1, 2, 3))
                        lpips = evaluator.pairwise(pred, target)
                        for i in range(7):
                            rows.append({'scene': scene, 'split_role': protocol['scenes'][scene],
                                         'condition': condition, 'start': start, 'frame': i, 'method': method,
                                         'mse': float(mse[i]), 'psnr': float(-10 * np.log10(mse[i])),
                                         'lpips': float(lpips[i])})
                        # Per-pixel MSE oracle must dominate every scalar convex mixture.
                        if method == 'oracle_blend': oracle_mse = mse
                        if method == 'oracle_select': select_mse = mse
                        if method == 'basicvsr_pp': stable_mse = mse
                        if method == 'realesrgan': gan_mse = mse
                    assert np.all(oracle_mse <= select_mse + 1e-9)
                    assert np.all(select_mse <= np.minimum(stable_mse, gan_mse) + 1e-9)
                    # Small visual record: fixed center frame, shared full crop, no ranking-based selection.
                    visual_names = ['basicvsr_pp', 'realesrgan', 'full_system', 'oracle_select', 'oracle_blend']
                    images = [gt[3]] + [np.asarray(outputs[n])[3] for n in visual_names]
                    labels = ['GT'] + visual_names
                    panel = np.full((288, 448 * len(images), 3), 255, np.uint8)
                    for j, (image, label) in enumerate(zip(images, labels)):
                        panel[32:, j * 448:(j + 1) * 448] = cv2.cvtColor(np.uint8(np.clip(image * 255 + .5, 0, 255)), cv2.COLOR_RGB2BGR)
                        cv2.putText(panel, label, (j * 448 + 8, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 1)
                    cv2.imwrite(str(out / f'{scene}_{start:02d}_{condition}.jpg'), panel)
                    csv_save(out / 'frame_metrics.csv', rows)
                    csv_save(out / 'frame_diagnostics.csv', diagnostics)
                    print(f'{scene}/{start}/{condition} complete; {len(diagnostics)}/112 frames; {time.time()-started:.1f}s', flush=True)
    summaries = []
    for scene in ['all', *protocol['scenes']]:
        for condition in protocol['conditions']:
            for method in outputs:
                group = [r for r in rows if r['condition'] == condition and r['method'] == method
                         and (scene == 'all' or r['scene'] == scene)]
                summaries.append({'scene': scene, 'condition': condition, 'method': method,
                                  'frames': len(group), **{k: float(np.mean([r[k] for r in group]))
                                                           for k in ['mse', 'psnr', 'lpips']}})
    csv_save(out / 'summary.csv', summaries)
    verification = {'complete': True, 'frames': len(diagnostics), 'metric_rows': len(rows),
                    'gate_sha_unchanged': sha(checkpoint) == protocol['checkpoint_sha256'],
                    'analytical_oracle_self_checks': True, 'per_frame_oracle_dominance_checks': True,
                    'seconds': time.time() - started, 'training_performed': False}
    (out / 'verification.json').write_text(json.dumps(verification, indent=2))
    print(json.dumps(verification), flush=True)


if __name__ == '__main__':
    main()

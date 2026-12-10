"""Count RGB-pixel error directions and overshoot on the existing development protocol."""
import os
os.environ.setdefault('USE_TF', '0')
import argparse
import csv
import hashlib
import json
import tarfile
from pathlib import Path

import cv2
import numpy as np
import torch

from vsr_project.basicvsr_pp import load_basicvsr_pp, infer_basicvsr_pp
from vsr_project.realesrgan import load_realesrgan, infer_realesrgan
from vsr_project.basicvsr import load_basicvsr, infer_basicvsr
from vsr_project.tecogan import load_tecogan, infer_tecogan
from evaluate_complete_fusion import stress

CATEGORIES = ['toward_and_better', 'toward_but_overshot_worse', 'away',
              'tangent', 'unchanged', 'toward_endpoint_tied']


def classify(stable, generated, target):
    s, g, y = [v.astype(np.float64) for v in (stable, generated, target)]
    delta, residual = g - s, y - s
    norm = np.mean(delta ** 2, axis=-1)
    dot = np.mean(delta * residual, axis=-1)
    before = np.mean(residual ** 2, axis=-1)
    after = np.mean((g - y) ** 2, axis=-1)
    half = np.mean(((s + g) / 2 - y) ** 2, axis=-1)
    changed = norm > 1e-16
    toward, away = changed & (dot > 1e-12), changed & (dot < -1e-12)
    masks = {
        'toward_and_better': toward & (after < before - 1e-12),
        'toward_but_overshot_worse': toward & (after > before + 1e-12),
        'away': away,
        'tangent': changed & (~toward) & (~away),
        'unchanged': ~changed,
        'toward_endpoint_tied': toward & (np.abs(after - before) <= 1e-12),
    }
    assert np.all(np.sum(list(masks.values()), axis=0) == 1)
    alpha_unbounded = np.divide(dot, norm, out=np.zeros_like(dot), where=changed)
    alpha = np.clip(alpha_unbounded, 0, 1)
    ideal = np.mean((s + alpha[..., None] * delta - y) ** 2, axis=-1)
    data = {'pixels': before.size, 'basicvsr_pp_mse': float(before.mean()),
            'realesrgan_mse': float(after.mean()), 'half_mse': float(half.mean()),
            'half_better_pixels': int(np.count_nonzero(half < before - 1e-12)),
            'half_worse_pixels': int(np.count_nonzero(half > before + 1e-12)),
            'half_tied_pixels': int(np.count_nonzero(np.abs(half - before) <= 1e-12)),
            'toward_better_but_past_closest_point_pixels': int(np.count_nonzero(masks['toward_and_better'] & (alpha_unbounded < 1))),
            'overshot_worse_but_half_helps_pixels': int(np.count_nonzero(masks['toward_but_overshot_worse'] & (half < before - 1e-12))),
            'ideal_mse_gain_total': float(np.sum(before - ideal)),
            'ideal_mse_gain_from_overshot_worse': float(np.sum((before - ideal)[masks['toward_but_overshot_worse']]))}
    for name, mask in masks.items():
        data[name + '_pixels'] = int(mask.sum())
        data[name + '_mse_change_sum'] = float(np.sum((after - before)[mask]))
    # Positive weights have the same initial direction; only endpoint/overshoot changes.
    half_masks = dict(masks)
    half_masks['toward_and_better'] = toward & (half < before - 1e-12)
    half_masks['toward_but_overshot_worse'] = toward & (half > before + 1e-12)
    half_masks['toward_endpoint_tied'] = toward & (np.abs(half - before) <= 1e-12)
    assert np.all(np.sum(list(half_masks.values()), axis=0) == 1)
    for name, mask in half_masks.items():
        data['weight05_' + name + '_pixels'] = int(mask.sum())
    return data, masks


def self_check():
    # Fixed scalar examples, represented by equal RGB values.
    s = np.full((1, 5, 3), .3)
    g = np.repeat(np.array([.35, .6, .2, .3, .45])[None, :, None], 3, axis=2)
    target = np.full_like(s, .4)
    counts, masks = classify(s, g, target)
    assert counts['toward_and_better_pixels'] == 2
    assert counts['toward_but_overshot_worse_pixels'] == 1
    assert counts['away_pixels'] == 1 and counts['unchanged_pixels'] == 1
    assert counts['toward_better_but_past_closest_point_pixels'] == 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pair', choices=['basicvsrpp-realesrgan', 'basicvsr-tecogan'],
                        default='basicvsrpp-realesrgan')
    parser.add_argument('--output', type=Path, help='Separate destination for an extended diagnostic')
    args = parser.parse_args()
    teco_pair = args.pair == 'basicvsr-tecogan'
    self_check()
    base = Path('results/part3_complete/oracle_development')
    out = base / ('pixel_direction_basicvsr_tecogan' if teco_pair else 'pixel_direction')
    if args.output is not None:
        out = args.output
    out.mkdir(exist_ok=True)
    if (out / 'verification.json').exists():
        raise FileExistsError('Completed pixel diagnostic already exists.')
    protocol = json.loads((base / 'protocol.json').read_text())
    sha = lambda p: hashlib.file_digest(p.open('rb'), 'sha256').hexdigest()
    archive_path = Path('data/testset_Vid4_gate_development.tar.gz')
    assert sha(archive_path) == protocol['archive_sha256']
    model_files = (['basicvsr_reds4_20120409-0e599677.pth', 'TecoGAN_official_x4.pth']
                   if teco_pair else list(protocol['expert_sha256']))
    model_hashes = {name: sha(Path('checkpoints') / name) for name in model_files}
    if not teco_pair:
        assert model_hashes == protocol['expert_sha256']
    (out / 'protocol.json').write_text(json.dumps({
        'source_protocol': str(base / 'protocol.json'), 'pair': args.pair,
        'expert_sha256': model_hashes, 'precision': 'float32 for both experts',
        'tecogan_warmup': 'five symmetric frames, recurrent state reset for each seven-frame clip' if teco_pair else None,
        'held_out_test': False, 'training_performed': False}, indent=2))
    recorded = {}
    with (base / 'frame_metrics.csv').open() as stream:
        for r in csv.DictReader(stream):
            if r['method'] in ['basicvsr_pp', 'realesrgan']:
                recorded[r['scene'], int(r['start']), r['condition'], int(r['frame']), r['method']] = float(r['mse'])
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if teco_pair:
        pp = load_basicvsr(Path('checkpoints') / model_files[0], device)
        gan = load_tecogan(Path('checkpoints') / model_files[1], device)
    else:
        pp = load_basicvsr_pp(Path('checkpoints') / model_files[0], device)
        gan = load_realesrgan(Path('checkpoints') / model_files[1], device)
    stable_metric = 'basicvsr_mse' if teco_pair else 'basicvsr_pp_mse'
    generative_metric = 'tecogan_mse' if teco_pair else 'realesrgan_mse'
    rng = np.random.default_rng(protocol['stress']['seed'])
    rows = []
    max_reproduction_error = 0.
    with tarfile.open(archive_path) as archive:
        members = {m.name: m for m in archive.getmembers()}
        def decode(name):
            image = cv2.imdecode(np.frombuffer(archive.extractfile(members[name]).read(), np.uint8), cv2.IMREAD_COLOR)
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        for scene in protocol['scenes']:
            names = sorted(n for n in members if n.startswith('Vid4/BIx4/' + scene + '/') and n.endswith('.png'))
            for start in protocol['clip_starts']:
                low, gt = [], []
                for name in names[start:start + 7]:
                    l, h = decode(name), decode(name.replace('/BIx4/', '/GT/'))
                    y, x = (l.shape[0] - 64) // 2, (l.shape[1] - 112) // 2
                    low.append(l[y:y + 64, x:x + 112])
                    gt.append(h[y * 4:(y + 64) * 4, x * 4:(x + 112) * 4])
                low, gt = np.stack(low), np.stack(gt)
                for condition in protocol['conditions']:
                    inputs = low if condition == 'clean' else stress(low, rng)
                    if teco_pair:
                        stable = infer_basicvsr(pp, inputs, device, use_amp=False)
                        generated = infer_tecogan(gan, inputs, device, warmup_frames=5, use_amp=False)
                    else:
                        stable = infer_basicvsr_pp(pp, inputs, device)
                        generated = infer_realesrgan(gan, inputs, device, use_amp=False)
                    for i in range(7):
                        data, masks = classify(stable[i, 4:-4, 4:-4], generated[i, 4:-4, 4:-4], gt[i, 4:-4, 4:-4])
                        if teco_pair:
                            data['basicvsr_mse'] = data.pop('basicvsr_pp_mse')
                            data['tecogan_mse'] = data.pop('realesrgan_mse')
                        else:
                            for method in ['basicvsr_pp', 'realesrgan']:
                                difference = abs(data[method + '_mse'] - recorded[scene, start, condition, i, method])
                                max_reproduction_error = max(max_reproduction_error, difference)
                                assert difference < 1e-8
                        rows.append({'scene': scene, 'start': start, 'condition': condition, 'frame': i, **data})
                    if teco_pair:
                        panel = np.full((288, 448 * 3, 3), 255, np.uint8)
                        for j, (image, label) in enumerate(zip([gt[3], stable[3], generated[3]], ['GT', 'BasicVSR', 'TecoGAN'])):
                            panel[32:, j * 448:(j + 1) * 448] = cv2.cvtColor(np.uint8(np.clip(image * 255 + .5, 0, 255)), cv2.COLOR_RGB2BGR)
                            cv2.putText(panel, label, (j * 448 + 8, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 0), 1)
                        cv2.imwrite(str(out / f'{scene}_{start:02d}_{condition}.png'), panel)
                    print(f'{scene}/{start}/{condition}: {len(rows)}/112 frames', flush=True)
    with (out / 'per_frame.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summaries = {}
    for scene in ['all', *protocol['scenes']]:
        for condition in protocol['conditions']:
            group = [r for r in rows if r['condition'] == condition and (scene == 'all' or r['scene'] == scene)]
            total = sum(r['pixels'] for r in group)
            result = {'frames': len(group), 'pixels': total}
            for key in rows[0]:
                if key.endswith('_pixels'):
                    result[key] = sum(r[key] for r in group)
                    result[key + '_percent'] = result[key] / total * 100
                elif key.endswith('_sum') or key.startswith('ideal_mse_gain'):
                    result[key] = sum(r[key] for r in group)
            assert sum(result[c + '_pixels'] for c in CATEGORIES) == total
            assert sum(result['weight05_' + c + '_pixels'] for c in CATEGORIES) == total
            for key in [stable_metric, generative_metric, 'half_mse']:
                result['mean_' + key] = float(np.mean([r[key] for r in group]))
                result['mean_' + key.replace('_mse', '_psnr')] = float(np.mean([-10 * np.log10(r[key]) for r in group]))
            summaries[scene + '/' + condition] = result
    (out / 'summary.json').write_text(json.dumps(summaries, indent=2))
    aggregate_rows = []
    for group, result in summaries.items():
        for category in CATEGORIES:
            aggregate_rows.append({'group': group, 'category': category,
                                   'weight': 1,
                                   'count': result[category + '_pixels'],
                                   'percent': result[category + '_pixels_percent'],
                                   'total_pixels': result['pixels']})
            aggregate_rows.append({'group': group, 'category': category,
                                   'weight': .5,
                                   'count': result['weight05_' + category + '_pixels'],
                                   'percent': result['weight05_' + category + '_pixels_percent'],
                                   'total_pixels': result['pixels']})
    with (out / 'category_counts.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(aggregate_rows[0]))
        writer.writeheader()
        writer.writerows(aggregate_rows)
    metadata = {'complete': True, 'frames': len(rows), 'pixels_per_condition': 6110720,
                'pixel_definition': 'RGB vector, one shared scalar interpolation weight; border 4 excluded',
                'toward_definition': 'dot(G-S,GT-S)>1e-12 using channel-mean dot product',
                'overshoot_definition': 'moves initially toward GT but full replacement increases RGB MSE',
                'tolerance': {'dot_and_mse': 1e-12, 'squared_displacement_unchanged': 1e-16},
                'pair': args.pair,
                'reproduction_max_mse_difference': None if teco_pair else max_reproduction_error,
                'expert_hashes_unchanged': all(sha(Path('checkpoints') / name) == digest for name, digest in model_hashes.items()),
                'self_checks_and_partition_checks': True, 'source_protocol': str(base / 'protocol.json'),
                'training_performed': False, 'not_independent_test': True}
    (out / 'verification.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps({k: summaries[k] for k in ['all/clean', 'all/stress']}, indent=2), flush=True)


if __name__ == '__main__':
    main()

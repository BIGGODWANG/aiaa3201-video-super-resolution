"""REDS subset: spatial-map labels, independent dense networks, actual-output validation.

Local LPIPS maps are receptive-field proxies, not independent pixel errors.
Their local argmin is not a globally optimal composite. Selection uses ordinary
scalar LPIPS / temporal LPIPS error on reconstructed validation clips.
"""
import os
os.environ.setdefault('USE_TF', '0')
import argparse
import csv
import hashlib
import json
from pathlib import Path
import cv2
import lpips
import numpy as np
import torch
from torch.nn import functional as F
from vsr_project.dense_routers import DenseMetricRouter, WEIGHTS, encode_pairs, predict_weights
from vsr_project.basicvsr_pp import load_basicvsr_pp, infer_basicvsr_pp
from vsr_project.realesrgan import load_realesrgan, infer_realesrgan
from vsr_project.perceptual_metrics import LPIPSEvaluator, compute_lpips_metrics
from vsr_project.metrics import evaluate_sequence
from vsr_project.io import read_rgb

DATA = Path('data/reds_dense_subset')
OUT = Path('results/dense_reds_v1')
METHODS = ['basicvsr_pp', 'uniform50', 'realesrgan', 'lpips', 'temporal', 'average']


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


@torch.inference_mode()
def local_maps(model, a, b, device):
    values = []
    for i in range(0, len(a), 2):
        ta = torch.as_tensor(a[i:i+2].transpose(0, 3, 1, 2).copy(), device=device)
        tb = torch.as_tensor(b[i:i+2].transpose(0, 3, 1, 2).copy(), device=device)
        values.append(model(ta * 2 - 1, tb * 2 - 1)[:, 0].cpu().numpy())
    return np.concatenate(values)


def prepare(protocol, device):
    cache = OUT / 'cache'
    cache.mkdir(parents=True, exist_ok=True)
    pp = load_basicvsr_pp('checkpoints/basicvsr_plusplus_reds4.pth', device)
    gan = load_realesrgan('checkpoints/RealESRGAN_x4plus.pth', device)
    local = lpips.LPIPS(net='alex', spatial=True, verbose=False).to(device).eval()
    for split in ['train', 'validation']:
        for scene in protocol[split]:
            start = protocol['starts'][scene]
            files = [f'{i:08d}.png' for i in range(start, start+7)]
            rng = np.random.default_rng(20261223 + int(scene))
            # Three fixed random training crops; one independent validation crop.
            count = 3 if split == 'train' else 1
            example = read_rgb(DATA / 'LR' / scene / files[0])
            for crop in range(count):
                y = int(rng.integers(0, example.shape[0]-64+1))
                x = int(rng.integers(0, example.shape[1]-64+1))
                path = cache / f'{split}_{scene}_{crop}.npz'
                if path.exists():
                    continue
                low = np.stack([read_rgb(DATA/'LR'/scene/f)[y:y+64,x:x+64] for f in files])
                gt = np.stack([read_rgb(DATA/'GT'/scene/f)[y*4:(y+64)*4,x*4:(x+64)*4] for f in files])
                s = infer_basicvsr_pp(pp, low, device)
                g = infer_realesrgan(gan, low, device, use_amp=False)
                gt_time = local_maps(local, gt[1:], gt[:-1], device)
                scores = []
                for weight in WEIGHTS:
                    pred = s + weight*(g-s)
                    spatial = local_maps(local, pred, gt, device).mean(0)
                    temporal = np.abs(local_maps(local, pred[1:], pred[:-1], device)-gt_time).mean(0)
                    scores.append(np.stack([spatial, temporal]))
                scores = np.stack(scores, axis=1)  # metric,candidate,H,W
                denominator = np.maximum(scores[:, :1].mean((-2,-1), keepdims=True), .01)
                gain = (scores[:, :1]-scores)/denominator
                # Store experts losslessly as float32, not a new compressed-image target.
                with path.with_suffix('.tmp').open('wb') as stream:
                    np.savez_compressed(stream, low=low, stable=s, generated=g, gt=gt,
                        gains=gain.astype(np.float16), scores=scores,
                        scene=scene, start=start, crop_xy=np.array([x,y]))
                path.with_suffix('.tmp').replace(path)
                print('cache', split, scene, crop, flush=True)
    del pp, gan, local
    torch.cuda.empty_cache()


def read_sample(path):
    with np.load(path) as data:
        sample = {key: data[key] for key in data.files}
    up = np.stack([cv2.resize(im, (256,256), interpolation=cv2.INTER_CUBIC) for im in sample['low']])
    sample['inputs'] = encode_pairs(up, sample['stable'], sample['generated'])
    return sample


def metric_values(pred, gt, evaluator, device):
    return compute_lpips_metrics(pred[:,4:-4,4:-4], gt[:,4:-4,4:-4], device,
                                 batch_size=2, evaluator=evaluator)


def validate_own(model, samples, metric, evaluator, device):
    model.eval()
    values = []
    for sample in samples:
        w = predict_weights(model, sample['inputs'], device)
        pred = sample['stable'] + w[None,...,None]*(sample['generated']-sample['stable'])
        values.append(metric_values(pred, sample['gt'], evaluator, device)[metric])
    return float(np.mean(values))


def train(protocol, device, steps):
    validation = [read_sample(p) for p in sorted((OUT/'cache').glob('validation_*.npz'))]
    training = sorted((OUT/'cache').glob('train_*.npz'))
    assert len(training)==72 and len(validation)==6
    evaluator = LPIPSEvaluator(device)
    records = {}
    for axis, (name, metric) in enumerate([('lpips','lpips'), ('temporal','tlpips_error')]):
        checkpoint = Path('checkpoints')/f'dense_reds_{name}_v1.pt'
        if checkpoint.exists():
            raise FileExistsError(f'Protect frozen checkpoint: {checkpoint}')
        torch.manual_seed(20261224+axis)
        rng = np.random.default_rng(20261224+axis)
        model = DenseMetricRouter().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.001)
        best = float('inf')
        history = []
        for step in range(1, steps+1):
            sample = read_sample(training[int(rng.integers(len(training)))])
            inputs = torch.as_tensor(sample['inputs'], device=device)
            target = torch.as_tensor(sample['gains'][axis].astype(np.float32), device=device)
            model.train()
            output = model(inputs).mean(0)
            # All candidates, each pixel; own metric only, with border exclusion.
            loss = F.smooth_l1_loss(output[1:,4:-4,4:-4], target[1:,4:-4,4:-4], beta=.1)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            if step % 50 == 0:
                print('train', name, step, float(loss.detach()), flush=True)
            if step % 200 == 0 or step == steps:
                score = validate_own(model, validation, metric, evaluator, device)
                history.append({'step':step, 'loss':float(loss.detach()), 'actual_validation_metric':score})
                if score < best:
                    best = score
                    torch.save({'state_dict':model.state_dict(), 'metric':name,
                        'selected_step':step,'protocol':protocol}, checkpoint)
                records[name] = {'history':history,'best_validation_metric':best,
                    'checkpoint_sha256':sha(checkpoint)}
                write_json(OUT/'training.json', records)
                print('validation', name, step, score, flush=True)
    return validation


def evaluate(samples, device):
    models = {}
    for name in ['lpips','temporal']:
        model = DenseMetricRouter().to(device)
        payload = torch.load(Path('checkpoints')/f'dense_reds_{name}_v1.pt', map_location=device, weights_only=False)
        model.load_state_dict(payload['state_dict']); model.eval(); models[name]=model
    evaluator = LPIPSEvaluator(device)
    rows = []
    for sample in samples:
        scene = str(sample['scene'])
        maps = {name:predict_weights(model,sample['inputs'],device) for name,model in models.items()}
        maps['average'] = (maps['lpips']+maps['temporal'])/2
        maps.update(basicvsr_pp=np.zeros((256,256)), uniform50=np.full((256,256),.5), realesrgan=np.ones((256,256)))
        current = []
        for method in METHODS:
            pred = sample['stable'] + maps[method][None,...,None]*(sample['generated']-sample['stable'])
            values = evaluate_sequence(pred, sample['gt'], crop=4)
            values.update(metric_values(pred,sample['gt'],evaluator,device))
            row = {'scene':scene,'start':int(sample['start']),'method':method,
                   **{key:values[key] for key in ['psnr','ssim','lpips','tlpips_error']}}
            rows.append(row); current.append(row)
        np.savez_compressed(OUT/f'{scene}_validation_weights.npz', **maps,
            oracle_lpips=WEIGHTS[sample['scores'][0].argmin(0)],
            oracle_temporal=WEIGHTS[sample['scores'][1].argmin(0)])
        plot(sample, current, maps)
        with (OUT/'validation_metrics.csv').open('w',newline='',encoding='utf-8-sig') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        print('evaluated validation',scene,flush=True)
    aggregate = {method:{key:float(np.mean([r[key] for r in rows if r['method']==method]))
                for key in ['psnr','ssim','lpips','tlpips_error']} for method in METHODS}
    write_json(OUT/'validation_summary.json', {'scope':'Six held-out validation videos, one 64x64 LR crop and seven frames each; used for checkpoint selection, not independent test.',
        'metrics':aggregate, 'average_beats_PP_and_uniform_on_both':all(aggregate['average'][k]<aggregate[b][k]
            for k in ['lpips','tlpips_error'] for b in ['basicvsr_pp','uniform50']),
        'limits':'Local oracle maps are proxy candidate answers, not globally optimal weights. No broad quality guarantee.'})


def plot(sample, rows, maps, folder=OUT, validation=True):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    from plot_six_way_bars import draw
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.unicode_minus':False})
    scene=str(sample['scene']); start=int(sample['start'])
    title=f'REDS独立视频验证｜{scene}｜标准输入' if validation else f'课程REDS4｜{scene}｜标准输入｜冻结模型'
    scope='1个64×64 LR裁剪；用于选模型，非独立测试。' if validation else '整帧；路由训练隔离；此前已分析过的课程视频。'
    if rows[0].get('split')=='train':
        title=f'REDS训练样本｜{scene}｜标准输入'
        scope='1个64×64 LR裁剪；已参与训练，仅检查拟合，不代表泛化。'
    if rows[0].get('temporal_control')=='direct_v1_frozen':
        title+='｜只更新LPIPS，时间网为旧版冻结对照'
    if rows[0].get('experiment_label')=='high_reference_only':
        title=title.replace('｜只更新LPIPS，时间网为旧版冻结对照','｜仅高权重加罚；时间网冻结')
    draw(rows,folder/f'{scene}_bars.png',title,
        f'第{start}–{start+6}帧；'+scope,[(f'第{start+3}帧',sample['gt'][3])])
    oracle=[WEIGHTS[sample['scores'][axis].argmin(0)] for axis in [0,1]]
    images=[*oracle,(oracle[0]+oracle[1])/2,maps['lpips'],maps['temporal'],maps['average']]
    fig,axes=plt.subplots(2,3,figsize=(12,9))
    temporal_label='时间网络（旧版冻结）' if rows[0].get('temporal_control')=='direct_v1_frozen' else '时间网络'
    for ax,im,label in zip(axes.flat,images,['GT局部LPIPS候选答案','GT局部时间候选答案','两答案均值（非共同最优）','LPIPS网络',temporal_label,'两网络权重均值']):
        plotted=ax.imshow(im,vmin=0,vmax=1,cmap='Blues');ax.set_title(label);ax.axis('off')
    fig.colorbar(plotted,ax=list(axes.flat),fraction=.025)
    fig.suptitle(f'REDS {scene} 第{start}–{start+6}帧｜逐像素权重；候选0:0.1:1\n局部LPIPS是邻域代理；答案不代表复合图像全局最优；片段内固定位置权重')
    fig.savefig(folder/f'{scene}_weights.png',dpi=150);plt.close(fig)
    with Image.open(folder/f'{scene}_bars.png') as a,Image.open(folder/f'{scene}_weights.png') as b:
        b=b.resize((a.width,round(b.height*a.width/b.width)))
        combined=Image.new('RGB',(a.width,a.height+b.height),'white');combined.paste(a,(0,0));combined.paste(b,(0,a.height))
        combined.save(folder/f'{scene}_combined.png')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['prepare','train','evaluate','all'],default='all')
    parser.add_argument('--steps',type=int,default=600);args=parser.parse_args()
    torch.set_num_threads(4);cv2.setNumThreads(2)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((DATA/'manifest.json').read_text())
    assert manifest['complete'] and len(manifest['records'])==420
    protocol=json.loads((DATA/'protocol.json').read_text())
    assert len(protocol['train'])==24 and len(protocol['validation'])==6
    assert not set(protocol['train']) & set(protocol['validation'])
    assert not set(protocol['train']+protocol['validation']) & set(protocol['excluded_evaluation'])
    protocol.update(candidate_weights=WEIGHTS.tolist(),architecture='two independent fully convolutional dense 11-score heads; PixelShuffle4',
        proxy='spatial LPIPS map; temporal absolute spatial-map change-distance error. Not calibrated uncertainty.',
        inputs='current/previous upsampled LR and both expert outputs, 18 channels; no GT',
        clip_rule='mean scores over six adjacent pairs; one dense fixed-image-coordinate map per clip',
        standard_only=True, train_crops_per_scene=3, validation_crops_per_scene=1,
        checkpoint_selection='each own scalar metric on actual composite validation output, every 200 steps',
        requested_steps=args.steps, manifest_sha256=sha(DATA/'manifest.json'),
        expert_sha256={name:sha(Path('checkpoints')/name) for name in ['basicvsr_plusplus_reds4.pth','RealESRGAN_x4plus.pth']})
    path=OUT/'protocol.json'
    if path.exists():
        assert json.loads(path.read_text())==protocol,'Protocol mismatch; use a new experiment folder'
    else:write_json(path,protocol)
    if args.stage in ['all','prepare']:prepare(protocol,device)
    if args.stage in ['all','train']:train(protocol,device,args.steps)
    if args.stage in ['all','evaluate']:
        evaluate([read_sample(p) for p in sorted((OUT/'cache').glob('validation_*.npz'))],device)


if __name__=='__main__':main()

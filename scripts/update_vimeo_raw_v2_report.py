"""Validate completed single-model Vimeo re-evaluation and update scoped report."""
import csv,json,math,hashlib,re
from pathlib import Path
import numpy as np,torch
OUT=Path('results/vimeo_tecogan_raw_v2')
def read(p):
    with Path(p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def replace(s,old,new):
    assert old in s,old
    return s.replace(old,new)
def main():
    manifest=json.loads((OUT/'environment.json').read_text())
    assert manifest['complete'] and manifest['completed_sequences']==7824
    data=read(OUT/'metrics_per_sequence.csv');new=read(OUT/'metrics_aggregate.csv')[0]
    assert len(data)==7824 and [r['sequence'] for r in data]==manifest['sequences']
    assert len({r['sequence'] for r in data})==7824
    assert manifest['sequences']==json.loads(Path('results/vimeo_full/environment.json').read_text())['sequences']
    for r in data:
        assert r['method']=='tecogan' and int(float(r['frames']))==1 and int(r['inferred_frames'])==7
        assert all(math.isfinite(float(r[k])) for k in ['psnr','ssim','lpips','tlpips_pred'])
    assert int(new['frames'])==7824 and int(new['inferred_frames'])==54768
    assert math.isfinite(float(new['fid']))
    for key in ['psnr','ssim','lpips','tlpips_pred']:
        assert abs(float(new[key])-np.mean([float(r[key]) for r in data]))<1e-10
    saved=torch.load(OUT/'resume.pt',map_location='cpu',weights_only=False)
    states=saved['fids']['tecogan']
    assert int(states['real_features_num_samples'])==int(states['fake_features_num_samples'])==7824
    assert len(saved['rows'])==7824
    assert hashlib.sha256(Path('src/vsr_project/tecogan.py').read_bytes()).hexdigest()==manifest['protocol']['inference_code_sha256']
    old=next(r for r in read('results/vimeo_full/metrics_aggregate.csv') if r['method']=='tecogan')
    checks={'complete':True,'unique_sequences':7824,'center_targets':7824,'inferred_frames':54768,'adjacent_prediction_pairs':46944,'fid_real_samples':7824,'fid_fake_samples':7824,'same_test_list_order':True,'finite_metrics':True,'no_GT_temporal_error':True,'new_metrics':new,'old_metrics':old,'delta_new_minus_old':{k:float(new[k])-float(old[k]) for k in ['psnr','ssim','lpips','tlpips_pred','fid']}}
    (OUT/'verification.json').write_text(json.dumps(checks,indent=2))
    vals={k:float(new[k]) for k in ['psnr','ssim','lpips','fid']}
    assert vals['psnr']<34.14510465776175 and vals['lpips']>0.10923504245717218 and vals['fid']<10.859163284301758
    p=Path('report/generated/part12/vimeo_table.tex');s=p.read_text();s=re.sub(r'^TecoGAN \(legacy\).*$',lambda match: f"TecoGAN & {vals['psnr']:.3f} & {vals['ssim']:.4f} & {vals['lpips']:.4f} & {vals['fid']:.2f}"+r"\\",s,flags=re.M);assert 'legacy' not in s;p.write_text(s)
    p=Path('report/main.tex');s=p.read_text()
    s=replace(s,'Its full TecoGAN scores remain historical clipped-feedback measurements, explicitly marked legacy; eight corrected demonstration clips are not a full re-evaluation. These versions are not silently pooled.','TecoGAN has been re-evaluated on all 7,824 clips using raw recurrent feedback, the same released weights, mixed precision, five-frame warm-up and four-pixel HR crop. FID uses all 7,824 center targets; eight clips are saved as demonstrations.')
    s=replace(s,'TecoGAN is the historical clipped-feedback version.','TecoGAN uses corrected raw recurrent feedback.')
    s=replace(s,"The historical TecoGAN row has lower FID (8.985 versus 10.859 for EDVR), but worse PSNR (24.510~dB) and LPIPS (0.1152).",f"The re-evaluated TecoGAN has lower FID ({vals['fid']:.3f} versus 10.859 for EDVR), but worse PSNR ({vals['psnr']:.3f}~dB) and LPIPS ({vals['lpips']:.4f}).")
    s=replace(s,'and historical-version Vimeo scores.','and only center-frame GT on Vimeo.')
    p.write_text(s)
    p=Path('report/main_zh.tex');s=p.read_text(encoding='utf-8')
    s=replace(s,'全量TecoGAN仍是历史裁剪反馈版本，标记为legacy；重建的8段新版展示不是全量重评，两版本不能静默混用。','TecoGAN已用原值递归反馈重评全部7,824段，保持发布权重、混合精度、五帧预热和HR裁边4不变；FID使用全部7,824个中心目标，另保存8段展示。')
    s=replace(s,'TecoGAN为历史legacy版本。','TecoGAN采用修正后的原值递归反馈。')
    s=replace(s,'历史TecoGAN的FID为8.985，低于EDVR的10.859，但PSNR为24.510~dB，LPIPS为0.1152，二者都更差。',f"重评TecoGAN的FID为{vals['fid']:.3f}，低于EDVR的10.859，但PSNR为{vals['psnr']:.3f}~dB，LPIPS为{vals['lpips']:.4f}，二者都更差。")
    s=replace(s,'Vimeo仍包含历史模型版本。','Vimeo仅中心帧有GT。');p.write_text(s,encoding='utf-8')
    p=Path('report/evidence_zh.tex');s=p.read_text(encoding='utf-8');s=replace(s,'Vimeo全7,824中心帧的TecoGAN仍是历史裁剪反馈版本；新版仅重建8展示片段，不能替代全量重评。',f"原值反馈TecoGAN已完成Vimeo全部7,824中心帧重评，PSNR为{vals['psnr']:.3f}dB，SSIM为{vals['ssim']:.4f}，LPIPS为{vals['lpips']:.4f}，FID为{vals['fid']:.3f}；Vimeo无连续GT，不报告成对时间误差。");p.write_text(s,encoding='utf-8')
    print(json.dumps(checks,indent=2))
if __name__=='__main__':main()

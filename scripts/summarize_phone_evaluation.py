"""Summarize verified phone artifacts and generate the report figure.

Use --update-report to also replace the wild-video sections in both TeX files.
Requires all six clips, all 24 metric rows and all 60 decoding checks.
"""
import argparse
import csv,json,os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path('tmp/matplotlib_phone').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2
import numpy as np

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--update-report',action='store_true')
args=parser.parse_args()
root=Path('results/phone_full')
metas=[json.loads(p.read_text()) for p in sorted(root.glob('phone*/manifest.json'))]
assert len(metas)==6 and all(m['complete'] for m in metas)
assert sum(m['frames'] for m in metas)==1412
for m in metas:
    source=cv2.VideoCapture(m['source'])
    expected=int(source.get(cv2.CAP_PROP_FRAME_COUNT));source.release()
    assert m['frames']==expected,(m['source'],m['frames'],expected)
checks=json.loads((root/'decode_checks.json').read_text())
assert len(checks)==60 and all(x['ok'] for x in checks)
rows=list(csv.DictReader((root/'unpaired_metrics.csv').open()))
assert len(rows)==24
records=[r for m in metas for r in m['coverage']]
alpha=np.mean([r['weight'] for r in records])*100
protected=np.mean([r['protected'] for r in records])*100
assert max(r['protected_max_abs_error'] for r in records)==0
summary={'clips':6,'frames':1412,'source_seconds':sum(m['seconds'] for m in metas),
         'frame_weighted_mean_gan_weight_percent':float(alpha),'frame_weighted_protected_percent':float(protected),
         'protected_max_abs_error':0,'videos_decoded':60,'paired_metrics':None,
         'metric_protocol':'decoded outputs resized 256x144; prediction-only adjacent LPIPS and input-flow-compensated MAE'}
for name in ['bicubic','basicvsr_pp','realesrgan','full_system']:
    selected=[r for r in rows if r['method']==name]
    summary[name]={k:float(np.average([float(r[k]) for r in selected],weights=[int(r['frames'])-1 for r in selected]))
                   for k in ['adjacent_lpips_256','warp_mae_256']}
(root/'summary.json').write_text(json.dumps(summary,indent=2))
fig,axes=plt.subplots(2,4,figsize=(7.2,2.8))
names=['bicubic','basicvsr_pp','realesrgan','full_system'];labels=['Bicubic','BasicVSR++','Real-ESRGAN','Complete fusion']
for row,(clip,(x,y)) in enumerate([('phone01',(480,100)),('phone04',(480,240))]):
    for col,(name,label) in enumerate(zip(names,labels)):
        bgr=cv2.imread(str(root/clip/f'center_{name}.png'))
        axes[row,col].imshow(cv2.cvtColor(bgr[y:y+180,x:x+320],cv2.COLOR_BGR2RGB))
        axes[row,col].set_axis_off()
        if row==0:axes[row,col].set_title(label,fontsize=8)
fig.subplots_adjust(left=0,right=1,top=.9,bottom=0,wspace=.02,hspace=.02)
fig.savefig('results/figures/phone_recordings.pdf',bbox_inches='tight',pad_inches=.02)
fig.savefig('results/phone_full/report_figure.png',dpi=200,bbox_inches='tight',pad_inches=.02)
plt.close(fig)
if args.update_report and Path('results/wild_active.json').exists():
    print('Current wild set is managed by update_wild_refresh_report.py; legacy night report update skipped.')
    raise SystemExit(0)
if not args.update_report:
    print(json.dumps(summary,indent=2))
    raise SystemExit(0)

english=rf'''\section{{Wild-Video Evaluation}}

We evaluate six team-recorded night-time phone clips, including intentionally zoom-blurred footage: all 1,412 frames (47.38\,s), at their source 29--30\,fps.
For bounded memory, each observation is area-resized to $320\times180$ before $4\times$ reconstruction to $1280\times720$; this is not native-720p-to-4K inference.
Blur reduces detail without necessarily reducing pixel dimensions. The clearer clip is not a registered HR target for the others.
Frozen BasicVSR++, Real-ESRGAN and complete fusion are compared against bicubic, using overlapping temporal context and continuous fusion state, without training or calibration on these recordings.
Figure~\ref{{fig:wild}} contrasts structural and foliage crops. Real-ESRGAN sharpens but alters structures; fusion remains conservative, with mean generative weight {alpha:.3f}\%.
Detected protected regions cover {protected:.2f}\% of pixels and match BasicVSR++ exactly before encoding, without establishing detector recall.
No paired accuracy or FID is claimed. Decoded-output adjacent LPIPS and input-flow-compensated MAE are supporting diagnostics, affected by motion, occlusions and compression; full CSVs and protocol accompany the videos.
All six full-length outputs have synchronized normal-speed and half-speed comparisons; all 60 result, map and comparison videos pass complete decoding.

\begin{{figure}}[t]
    \centering
    \includegraphics[width=\linewidth]{{../results/figures/phone_recordings.pdf}}
    \caption{{Team-recorded phone video: corresponding shopfront (top) and foliage (bottom) crops. Generative sharpening can alter structure; fusion stays conservative. Inputs are pre-resized; no crop is HR ground truth.}}
    \label{{fig:wild}}
\end{{figure}}

'''
path=Path('report/main.tex');text=path.read_text(encoding='utf-8')
start=text.index('\\section{Wild-Video Evaluation}');end=text.index('\\section{Limitations and Reproducibility}',start)
text=text[:start]+english+text[end:]
text=text.replace('The public clip is explicitly a proxy, not a substitute for the team-recorded phone/webcam clip requested by the brief.',
                  'The public clip remains a reproducible proxy; six team-recorded phone clips are evaluated separately in Sec.~7.')
text=text.replace('The fusion is inference-only and cannot recover information absent from both experts.\nIts temporal uncertainty uses frame differences rather than motion-compensated residuals, so genuine object motion can be mistaken for instability.',
                  'The original fusion is hand-crafted; the extension trains only its risk gate. Neither can recover information absent from both experts.\nThe original temporal heuristic uses frame differences; the extension uses motion-compensated features, which still depend on imperfect flow and occlusion handling.')
path.write_text(text,encoding='utf-8')

chinese=rf'''\section{{真实视频评估}}
我们评估了六段团队自录夜间手机视频，其中部分通过变焦故意降低清晰度：全部1,412帧，共47.38秒，保留原始约29--30帧／秒播放速度。为限制显存，先将每帧按区域面积缩放至$320\times180$，再进行4倍超分，输出$1280\times720$；这不是原始720p直接升至4K。模糊会减少细节，但文件像素尺寸不一定减少。较清晰的一段也不是其他片段经过配准的高清真值。

使用冻结的BasicVSR++、Real-ESRGAN和完整融合系统，并以双三次插值作对照。时间分块保留相邻上下文，融合状态跨块连续，不使用这六段视频训练、调参或重新校准。图~\ref{{fig:wild}}对比店面结构与树叶纹理的同位置裁剪。Real-ESRGAN增强锐利感，也会改变结构；融合保持保守，平均生成专家权重为{alpha:.3f}\%。检测保护区平均覆盖{protected:.2f}\%像素，编码前与BasicVSR++逐像素完全相同，但这不能证明所有真实文字或人脸都被检测到。

没有高清真值，不报告成对准确率或FID。对已编码输出计算的相邻帧LPIPS、基于输入光流的补偿MAE只作为辅助诊断，仍受真实运动、遮挡与压缩影响；完整CSV及计算协议随视频保留。六段均生成全长同步正常速度和半速对比，全部60个结果、掩模及对比视频均通过完整解码。

\begin{{figure}}[htbp]\centering
\includegraphics[width=.95\linewidth]{{../results/figures/phone_recordings.pdf}}
\caption{{团队自录手机视频：上行为店面、下行为植被的同位置裁剪。生成式锐化可能改变结构，融合保持保守。输入经过预缩放，图中没有高清真值。}}\label{{fig:wild}}\end{{figure}}

'''
path=Path('report/main_zh.tex');text=path.read_text(encoding='utf-8')
start=text.index('\\section{真实视频评估}');end=text.index('\\section{局限与可复现性}',start)
text=text[:start]+chinese+text[end:]
text=text.replace('该公开视频明确是代理素材，不能替代要求的团队自录手机／摄像头视频。','该公开视频保留为可复现代理；六段团队自录手机视频另见第7节。')
text=text.replace('融合属于推理式处理，无法恢复两个专家都没有的信息。其时间不确定性使用帧差而非运动补偿残差，因此真实运动可能被误认为不稳定。',
                  '原始融合采用手工规则，扩展系统只训练风险门控；两者都无法恢复两个专家均没有的信息。原始时间启发式使用帧差，扩展系统则使用运动补偿特征，但仍依赖不完美的光流估计和遮挡处理。')
path.write_text(text,encoding='utf-8')
print(json.dumps(summary,indent=2))

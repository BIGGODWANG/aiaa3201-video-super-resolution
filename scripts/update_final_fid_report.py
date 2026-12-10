"""Integrate verified fixed-protocol FID without changing reported four-metric results."""
from pathlib import Path
import json
root=Path(__file__).resolve().parents[1]
a=json.loads((root/'results/part3_fid_complete/vgg_hard_route_v2.json').read_text())
b=json.loads((root/'results/part3_fid_complete/vgg_hard_reds_val_v2.json').read_text())
methods=['basicvsr_pp','tecogan','vgg_hard','vgg_hard_semantic']
assert a['complete'] and b['complete'] and a['targets']==28 and b['targets']==210
x='/'.join(f'{a["fid"][m]:.3f}' for m in methods)
y='/'.join(f'{b["fid"][m]:.3f}' for m in methods)
p=root/'report/main.tex';s=p.read_text(encoding='utf-8-sig')
needle='\\end{minipage}\\hfill\\begin{minipage}[t]{.48\\textwidth}\\small'
paragraph=f'\nFID on all 28/210 targets, in PP/Teco/raw/semantic order, is {x} and {y}, respectively. Outputs are reconstructed with the same FP32 experts, frozen masks and crop 4; PSNR/SSIM reproduce the recorded results. Semantic FID is worse than PP. These small, correlated-sample distribution scores do not overturn the LPIPS-specific gain.\n'
if 'FID on all 28/210 targets' not in s:
    assert needle in s;s=s.replace(needle,paragraph+needle)
s=s.replace('seven-frame inputs of $112\\times64$','seven-frame inputs of $112\\times64$')
s=s.replace('FID uses all 7,824 center targets; eight clips are saved as demonstrations.', 'FID uses all 7,824 center targets. Processed seven-frame videos for all clips accompany the submission; eight fixed clips are also used as demonstrations.')
p.write_text(s,encoding='utf-8')
p=root/'report/main_zh.tex';s=p.read_text(encoding='utf-8-sig')
needle='\\subsection{视觉证据与对照能说明什么}'
if needle not in s:
    # Locate the actual subsection after the expanded-results paragraph.
    anchor=s.index('LPIPS在24段改善')
    cut=s.index('\\subsection',anchor)
else:cut=s.index(needle)
paragraph=f'\n同协议FID分别使用全部28/210目标；按PP、TecoGAN、分歧硬选择、语义硬选择顺序，结果为{x}与{y}。本轮以相同FP32专家和冻结掩码重建输出，RGB裁边4，PSNR/SSIM复现原成绩；未使用有损视频或仅中心图代替全帧分布。语义硬选择FID劣于PP，因此改善限于LPIPS与时间距离误差。小样本且帧间相关，FID不跨数据集直接排名。\n'
if '同协议FID分别使用全部28/210目标' not in s:s=s[:cut]+paragraph+s[cut:]
s=s.replace('仅保存8段演示', '完整处理视频另行提交，并保留8段固定演示')
p.write_text(s,encoding='utf-8')
p=root/'report/evidence_zh.tex';s=p.read_text(encoding='utf-8-sig')
needle='新报告不含旧连续混合'
paragraph=f'Part~3同协议FID使用全部28/210目标；按PP、TecoGAN、分歧硬选择、语义硬选择顺序，为{x}与{y}。重建FP32输出复现原PSNR/SSIM，沿用冻结掩码和RGB裁边4；语义方案FID仍劣于PP。\n\n'
if 'Part~3同协议FID使用全部28/210目标' not in s:s=s.replace(needle,paragraph+needle)
p.write_text(s,encoding='utf-8')
print('FID report paragraphs added:',x,y)

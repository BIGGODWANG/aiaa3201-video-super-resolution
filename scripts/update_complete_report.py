"""Integrate validated 344-frame results and evidence figures into both report languages."""
import argparse,json,re
from pathlib import Path
from merge_complete_heldout import read_csv


def replace_between(text,start,end,replacement):
    a=text.index(start);b=text.index(end,a)
    return text[:a]+replacement+text[b:]


def figure(path,label,caption,chinese=False,column=False):
    kind='figure' if chinese else 'figure*'
    width=r'.95\linewidth' if chinese else (r'.48\textwidth' if column else r'.98\textwidth')
    return '\n'+rf'\begin{{{kind}}}[t]\centering\includegraphics[width={width}]{{../results/part3_complete/visuals344/{path}.pdf}}\caption{{{caption}}}\label{{{label}}}\end{{{kind}}}'+'\n\n'


def remove_old_figure(text,filename):
    # Current reports use IfFileExists wrappers for the older figures.
    pattern=r'\\IfFileExists\{\.\./results/figures/'+re.escape(filename)+r'\}\{.*?\\end\{figure\*?\}\}\{\}'
    return re.sub(pattern,'',text,flags=re.S)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('results/part3_complete/reds4_heldout344_v2'))
    args=p.parse_args();protocol=json.loads((args.root/'protocol.json').read_text());assert protocol['complete'] and protocol['frames_per_condition']==344
    aggregate=read_csv(args.root/'aggregate.csv');lookup={(r['mode'],r['method']):{k:float(v) for k,v in r.items() if k not in ['mode','method']} for r in aggregate}
    changes=json.loads((args.root/'comparisons.json').read_text());comparison={(r['mode'],r['baseline']):r for r in changes}
    diagnostics={r['mode']:r for r in read_csv(args.root/'diagnostic_summary.csv')}
    c=lookup['clean','full_system'];cp=lookup['clean','basicvsr_pp'];co=lookup['clean','old_hybrid']
    st=lookup['stress','full_system'];sp=lookup['stress','basicvsr_pp'];so=lookup['stress','old_hybrid'];su=lookup['stress','uniform_pp_gan']
    gain=comparison['clean','old_hybrid'];fusion=comparison['clean','basicvsr_pp'];ci=fusion['lpips_delta_sequence_cluster_95ci']
    lpips_verb='reduces' if fusion['lpips_reduction_percent']>=0 else 'increases'
    lpips_cn='降低' if fusion['lpips_reduction_percent']>=0 else '提高'
    names={'basicvsr':'BasicVSR','old_hybrid':'Original hybrid','basicvsr_pp':'BasicVSR++','realesrgan':'Real-ESRGAN','uniform_pp_gan':r'Uniform 50\%',
           'learned_no_semantic':'No semantic gate','learned_no_temporal':'No weight smoothing','full_system':'Full system'}
    for chinese in [False,True]:
        caption=(r'冻结v2保留测试：REDS4每序列第14--99帧，每种条件344个目标。RGB、裁4个HR边缘像素。受损输入加模糊$\sigma=0.8$、噪声$8/255$及JPEG质量70；排除时间块边界，共292对。不是早期400帧全量结果。' if chinese else
                 r'Frozen v2 held-out test: REDS4 frames 14--99 per sequence, 344 targets per condition. RGB, four-pixel crop. Stress: blur $\sigma=0.8$, noise $8/255$, JPEG quality 70. Temporal errors use 292 within-chunk pairs. These are not the earlier full-400-frame results.')
        lines=[r'\begin{table*}[t]',r'\centering',r'\caption{'+caption+'}',r'\label{tab:complete}',r'\small']
        if chinese:lines.append(r'\begin{fittable}')
        lines += [r'\begin{tabular}{lrrrrrr}',r'\toprule',r' & \multicolumn{3}{c}{'+('标准输入' if chinese else 'Official clean inputs')+r'} & \multicolumn{3}{c}{'+('固定人工受损输入' if chinese else 'Fixed synthetic stress inputs')+r'}\\',
                  ('方法' if chinese else 'Method')+r' & PSNR$\uparrow$ & LPIPS$\downarrow$ & '+('时序LPIPS误差' if chinese else 'tLPIPS error')+r'$\downarrow$ & PSNR$\uparrow$ & LPIPS$\downarrow$ & '+('时序LPIPS误差' if chinese else 'tLPIPS error')+r'$\downarrow$\\',r'\midrule']
        cn={'Original hybrid':'原融合系统','Uniform 50\\%':'均匀50\\%混合','No semantic gate':'移除语义门控','No weight smoothing':'移除权重平滑','Full system':'完整系统'}
        for method,label in names.items():
            values=[]
            for mode in ['clean','stress']:
                row=lookup[mode,method];values += [f"{row['psnr']:.3f}",f"{row['lpips']:.4f}",f"{row['tlpips_error']:.4f}"]
            lines.append((cn.get(label,label) if chinese else label)+' & '+' & '.join(values)+r'\\')
        lines += [r'\bottomrule',r'\end{tabular}']
        if chinese:lines.append(r'\end{fittable}')
        lines.append(r'\end{table*}')
        Path('report/generated/'+('zh/' if chinese else '')+'complete_fusion_table.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    captions={
        'core':('Fixed corresponding crops (000/31 and 011/31): GT, original hybrid, stronger backbone, generative expert and full fusion. The backbone upgrade and fusion contribution are separated.',
                '固定同位置裁剪（000/31和011/31）：真值、原融合、升级骨干、生成专家与完整融合，区分骨干升级和融合本身的贡献。'),
        'maps':('Detected protection (red) on 011/31; actual GAN weight on 000/31, with a fixed 0--0.25 scale. Different labeled frames. Protection is exact where detected, not a guarantee of detector correctness.',
                '011/31的检测保护区（红色）；000/31的实际生成权重，固定0--0.25色标。两者为已标明的不同帧。保护区约束精确成立，不代表检测一定正确。'),
        'failure':('Synthetic-stress failure: the new block with the largest full-system LPIPS, selected explicitly as a negative example. This exposes backbone/degradation mismatch, not solely fusion error; all blocks remain in the aggregate.',
                   '人工受损失败案例：明确选取新增测试中完整系统LPIPS最高的块。它暴露骨干与退化不匹配，并非把全部错误归因于融合；所有块均计入总体成绩。'),
        'phone':('Phone02: original recorded observation (not GT), bicubic, BasicVSR++, Real-ESRGAN and fusion. The latter four use pre-resized input; a sharper-looking contour does not establish correct recovery.',
                 '自录phone02：原始拍摄观测（不是GT）、插值、BasicVSR++、Real-ESRGAN和融合。后四者使用预缩放输入；轮廓看似锐利并不能证明恢复正确。')}
    path=Path('report/main.tex');text=path.read_text(encoding='utf-8');original_cites=set(re.findall(r'\\cite\{([^}]+)\}',text))
    if r'\setcounter{dbltopnumber}{4}' not in text:
        text=text.replace(r'\usepackage{xcolor}',r'\usepackage{xcolor}'+'\n'+r'\setcounter{dbltopnumber}{4}'+'\n'+r'\renewcommand{\dbltopfraction}{.9}'+'\n'+r'\renewcommand{\textfraction}{.05}')
    abstract=rf'''We extend fusion with BasicVSR++, semantic texture routing, text/face protection and learned pixel-risk estimates.
On 344 reserved REDS4 frames per condition, clean-input fusion reaches {c['psnr']:.3f}~dB and {c['lpips']:.4f} LPIPS. Relative to BasicVSR++ alone, it {lpips_verb} LPIPS by {abs(fusion['lpips_reduction_percent']):.2f}\%, with PSNR changing by {fusion['psnr_delta_db']:+.3f}~dB. Most improvement over the old hybrid comes from the backbone; stress inputs and cross-domain calibration remain limited. Six team-recorded night clips demonstrate conservative behavior without establishing recovery accuracy.
'''
    text=replace_between(text,'We extend fusion with BasicVSR++','Code and reproduction instructions:',abstract)
    data=r'''For the learned extension, gate training uses Night Flight and Vid4 calendar/foliage/walk crops; Vid4 city and separated Night Flight frames supply calibration. Vid4 is development data. REDS4 frames 0--13 are development checks and excluded. Frozen v2 is evaluated on frames 14--99 of each sequence: 344 targets per condition. The original 56 held-out targets are reused; 288 new targets extend the same seeded blur/noise/JPEG stream, without fitting on test data. Seven-frame inference chunks reset recurrent state; final two-frame chunks receive frame weights of two, and temporal metrics use 292 within-chunk pairs. Stress adds LR blur $\sigma=0.8$, noise $8/255$, and JPEG quality 70. GT enters metrics, not deployed fusion. This is separate from the earlier 400-frame/Vimeo comparisons, which have not been rerun with the new gate.

'''
    text=replace_between(text,'For the learned extension, gate training','All paired metrics use',data)
    text=re.sub(r'(?:In the original full benchmark, )*BasicVSR uses mixed precision and overlapping 20-frame chunks;',
                'In the original full benchmark, BasicVSR uses mixed precision and overlapping 20-frame chunks;',text)
    for filename in ['benchmark_metrics.pdf','comparison_000_050.pdf','fusion_ablation.pdf']:text=remove_old_figure(text,filename)
    text=text.replace(' in Fig.~\\ref{fig:qualitative}','')
    ns=lookup['clean','learned_no_semantic'];nt=lookup['clean','learned_no_temporal'];cu=lookup['clean','uniform_pp_gan']
    section=rf'''\subsection{{Learned Semantic/Risk Extension}}

\input{{generated/complete_fusion_table.tex}}
Table~\ref{{tab:complete}} separates backbone and fusion effects. On 344 clean targets, full fusion reaches {c['psnr']:.3f}~dB/{c['lpips']:.4f} LPIPS, versus the old hybrid's {co['psnr']:.3f}/{co['lpips']:.4f}. Much of this comes from BasicVSR++ ({cp['psnr']:.3f}/{cp['lpips']:.4f}). Fusion alone {lpips_verb} LPIPS by {abs(fusion['lpips_reduction_percent']):.2f}\%, with PSNR change {fusion['psnr_delta_db']:+.3f}~dB. The LPIPS-difference sequence-cluster bootstrap interval is $[{ci[0]:.5f},{ci[1]:.5f}]$; only four scenes limit precision, and 52 temporal blocks are not independent scenes.

Without semantic gating, clean PSNR/LPIPS is {ns['psnr']:.3f}/{ns['lpips']:.4f}; without smoothing it is {nt['psnr']:.3f}/{nt['lpips']:.4f}. No component is claimed to improve every metric. Fixed crops (Fig.~\ref{{fig:qualitative}}) and masks/weights (Fig.~\ref{{fig:protection}}) expose what changes. All detected protected pixels match the backbone exactly before encoding. A face-mask false positive on a wheel (000/59, retained in the evidence pack) shows why this does not establish detection accuracy.

Under stress, full LPIPS is {st['lpips']:.4f}, versus {sp['lpips']:.4f} for BasicVSR++ and {so['lpips']:.4f} for the old hybrid. Uniform blending reaches {su['lpips']:.4f}, but clean PSNR is only {cu['psnr']:.3f}~dB. Figure~\ref{{fig:stress_failure}} explicitly shows the worst new stress block, without excluding it from scores.
Sample-weighted mean block ECE is {float(diagnostics['clean']['mean_block_ece']):.3f}/{float(diagnostics['stress']['mean_block_ece']):.3f} (clean/stress); Brier scores are {float(diagnostics['clean']['brier']):.3f}/{float(diagnostics['stress']['brier']):.3f}. Reliability curves cover the 288 new targets with stored bin statistics. Conservative gating and imperfect cross-domain calibration therefore remain limitations.
Always predicting zero benefit gives Brier {float(diagnostics['clean']['zero_benefit_probability_brier']):.4f}/{float(diagnostics['stress']['zero_benefit_probability_brier']):.4f}, exposing the rare-event calibration baseline.
The development calibration event rate is {protocol['development_calibration_positive_fraction']*100:.1f}\%, versus {float(diagnostics['clean']['positive_fraction'])*100:.2f}\%/{float(diagnostics['stress']['positive_fraction'])*100:.2f}\% on the held-out grid, consistent with substantial event-frequency shift.

'''
    section+=figure('core_comparison','fig:qualitative',captions['core'][0])+figure('protection_weights_column','fig:protection',captions['maps'][0],column=True)+figure('failure_stress','fig:stress_failure',captions['failure'][0])
    text=replace_between(text,r'\subsection{Learned Semantic/Risk Extension}',r'\section{Wild-Video Evaluation}',section)
    phone_start=text.index(r'\section{Wild-Video Evaluation}')
    text=text[:phone_start]+re.sub(r'\\begin\{figure\}\[t\].*?phone_recordings\.pdf.*?\\end\{figure\}',lambda _:figure('failure_phone','fig:wild',captions['phone'][0]),text[phone_start:],flags=re.S)
    # Queue the wide phone figure at its section heading, before the paragraph
    # can cross a page boundary and defer an otherwise small float to page nine.
    wild=text[phone_start:]
    phone=re.search(r'\\begin\{figure\*\}\[t\].*?failure_phone\.pdf.*?\\end\{figure\*\}',wild,re.S)
    if phone:
        phone_block=phone.group(0);wild=wild[:phone.start()]+wild[phone.end():]
        wild=wild.replace(r'\section{Wild-Video Evaluation}',r'\section{Wild-Video Evaluation}'+'\n'+phone_block,1)
    text=text[:phone_start]+wild
    if ci[0]<=0<=ci[1]:text=text.replace('only four scenes limit precision, and 52 temporal blocks are not independent scenes.','the interval includes zero, so robust fusion improvement is not established. Only four scenes limit precision; 52 blocks are not independent scenes.')
    text=text.replace('contrasts structural and foliage crops. Real-ESRGAN sharpens but alters structures;','shows an unpaired blur case. Real-ESRGAN sharpens but can alter structures;')
    conclusion=rf'''\section{{Conclusion}}

BasicVSR leads paired fidelity in the original full REDS4/Vimeo comparisons. Frozen v2 adds explicit protection and learned routing; 344 held-out targets per condition separate its backbone upgrade from the smaller fusion contribution. Fusion {lpips_verb} clean LPIPS by {abs(fusion['lpips_reduction_percent']):.2f}\% relative to BasicVSR++, with PSNR change {fusion['psnr_delta_db']:+.3f}~dB. Stress failures, detector errors, calibration shift and six real night clips limit the claim. Better expert complementarity and cross-domain calibration remain future work.

'''
    text=replace_between(text,r'\section{Conclusion}',r'\clearpage',conclusion)
    assert set(re.findall(r'\\cite\{([^}]+)\}',text))==original_cites
    text=re.sub(r'\n{3,}','\n\n',text)
    path.write_text(text,encoding='utf-8')
    path=Path('report/main_zh.tex');text=path.read_text(encoding='utf-8');text=text.replace('2026年12月7日','2026年12月8日')
    abstract=rf'''我们进一步引入BasicVSR++、语义纹理路由、文字／人脸保护和学习式像素风险估计。每种条件评估344个保留REDS4目标；标准输入下完整融合达到{c['psnr']:.3f}~dB和{c['lpips']:.4f} LPIPS。相对BasicVSR++，融合使LPIPS{lpips_cn}{abs(fusion['lpips_reduction_percent']):.2f}\%，PSNR变化为{fusion['psnr_delta_db']:+.3f}~dB。相对旧融合的提升主要来自骨干升级；受损输入与跨域校准仍有限。六段自录夜景展示保守处理行为，但不能证明恢复准确率。

'''
    text=replace_between(text,'我们进一步引入BasicVSR++','代码与复现说明',abstract)
    data=r'''学习式扩展使用Night Flight和Vid4 calendar／foliage／walk裁剪块训练；Vid4 city及分离Night Flight帧用于校准。Vid4属于开发数据。REDS4第0--13帧属于开发检查，排除在测试外。冻结v2评估每序列第14--99帧，每种输入条件344个目标。复用原56帧，新增288帧接续同一个受损随机流，不用测试数据拟合。七帧块重置循环状态；最后两帧块按两帧加权，时间指标使用292个块内相邻帧对。受损输入添加LR模糊$\sigma=0.8$、噪声$8/255$及JPEG质量70。GT只用于指标，不进入部署融合。此实验独立于早期400帧和Vimeo全量比较，后两者没有用新门控重跑。

'''
    text=replace_between(text,'学习式扩展用独立Night Flight','所有成对指标使用',data) if '学习式扩展用独立Night Flight' in text else replace_between(text,'学习式扩展使用Night Flight','所有成对指标使用',data)
    for filename in ['benchmark_metrics.pdf','comparison_000_050.pdf','fusion_ablation.pdf']:text=remove_old_figure(text,filename)
    section=rf'''\subsection{{学习式语义／风险扩展}}
\input{{generated/zh/complete_fusion_table.tex}}
表~\ref{{tab:complete}}区分骨干与融合贡献。在344个标准输入目标上，完整融合达到{c['psnr']:.3f}~dB／{c['lpips']:.4f} LPIPS，旧融合为{co['psnr']:.3f}／{co['lpips']:.4f}；大部分提升来自BasicVSR++（{cp['psnr']:.3f}／{cp['lpips']:.4f}）。融合本身使LPIPS{lpips_cn}{abs(fusion['lpips_reduction_percent']):.2f}\%，PSNR变化{fusion['psnr_delta_db']:+.3f}~dB。按序列聚类自助采样，LPIPS差值区间为$[{ci[0]:.5f},{ci[1]:.5f}]$；只有四个场景，精度有限，52个时间块不能当作独立场景。

移除语义门控后，标准输入PSNR／LPIPS为{ns['psnr']:.3f}／{ns['lpips']:.4f}；移除平滑为{nt['psnr']:.3f}／{nt['lpips']:.4f}，不宣称每个组件都改善所有指标。固定裁剪（图~\ref{{fig:qualitative}}）及保护／权重图（图~\ref{{fig:protection}}）展示实际改动。检测保护像素编码前与骨干输出完全一致；但000/59出现车轮被误判成人脸的情况，已作为证据包的失败案例，不能据保护约束宣称检测正确。

受损输入下，完整融合LPIPS为{st['lpips']:.4f}，BasicVSR++为{sp['lpips']:.4f}，旧融合为{so['lpips']:.4f}。均匀混合为{su['lpips']:.4f}，但其标准输入PSNR仅{cu['psnr']:.3f}~dB。图~\ref{{fig:stress_failure}}明确展示新增受损测试中最差的块，且该块保留在全部成绩中。
按样本数加权的块平均ECE在标准／受损条件为{float(diagnostics['clean']['mean_block_ece']):.3f}／{float(diagnostics['stress']['mean_block_ece']):.3f}，Brier分数为{float(diagnostics['clean']['brier']):.3f}／{float(diagnostics['stress']['brier']):.3f}。可靠性曲线只覆盖保存了分箱统计的新增288帧。保守门控与跨域校准不足仍限制结论。
始终预测零获益的简单基线，Brier为{float(diagnostics['clean']['zero_benefit_probability_brier']):.4f}／{float(diagnostics['stress']['zero_benefit_probability_brier']):.4f}，用于揭示稀少正例下的校准基线。
开发校准样本的获益事件比例为{protocol['development_calibration_positive_fraction']*100:.1f}\%，保留测试采样网格则为{float(diagnostics['clean']['positive_fraction'])*100:.2f}\%／{float(diagnostics['stress']['positive_fraction'])*100:.2f}\%，与明显的事件频率变化相符。

'''
    section+=figure('core_comparison','fig:qualitative',captions['core'][1],True)+figure('protection_weights_column','fig:protection',captions['maps'][1],True)+figure('failure_stress','fig:stress_failure',captions['failure'][1],True)
    text=replace_between(text,r'\subsection{学习式语义／风险扩展}',r'\section{真实视频评估}',section)
    phone_start=text.index(r'\section{真实视频评估}')
    text=text[:phone_start]+re.sub(r'\\begin\{figure\}\[htbp\].*?phone_recordings\.pdf.*?\\end\{figure\}',lambda _:figure('failure_phone','fig:wild',captions['phone'][1],True),text[phone_start:],flags=re.S)
    if ci[0]<=0<=ci[1]:text=text.replace('只有四个场景，精度有限，52个时间块不能当作独立场景。','区间包含零，尚不能确立稳健融合增益。只有四个场景，精度有限，52个时间块不能当作独立场景。')
    text=text.replace('对比店面结构与树叶纹理的同位置裁剪。Real-ESRGAN增强锐利感，也会改变结构；','展示无配对模糊案例。Real-ESRGAN增强锐利感，也可能改变结构；')
    conclusion=rf'''\section{{结论}}
在早期REDS4与Vimeo全量比较中，BasicVSR的成对保真度领先。冻结v2加入显式保护和学习式路由；每种条件344个保留目标区分了骨干升级与较小的融合贡献。相对BasicVSR++，融合令标准输入LPIPS{lpips_cn}{abs(fusion['lpips_reduction_percent']):.2f}\%，PSNR变化{fusion['psnr_delta_db']:+.3f}~dB。受损失败、检测错误、校准漂移及六段真实夜景限制了结论。更强的专家互补性与跨域校准仍属未来工作。

'''
    text=replace_between(text,r'\section{结论}',r'\clearpage',conclusion)
    text=re.sub(r'\n{3,}','\n\n',text)
    path.write_text(text,encoding='utf-8')
    # Standalone illustrated Chinese evidence pack; the submission report keeps its page budget.
    prefix=r'''\documentclass[11pt,a4paper]{article}
\usepackage{fontspec}
\setmainfont[BoldFont=SimHei,ItalicFont=SimSun]{SimSun}
\XeTeXlinebreaklocale "zh"
\XeTeXlinebreakskip=0pt plus 1pt
\usepackage[margin=19mm]{geometry}
\usepackage{graphicx,booktabs,amsmath,url}
\setlength{\parskip}{.5em}
\setlength{\parindent}{2em}
\newcommand{\evidenceimage}[2]{\begin{center}\includegraphics[width=#1\linewidth]{../results/part3_complete/visuals344/#2.pdf}\end{center}}
\begin{document}
\begin{center}{\LARGE 344帧保留验证：结果与图解}\par Zhirui CAI / Group 5\par 2026年12月8日\end{center}
'''
    pack=prefix+rf'''\section*{{1. 怎样判断效果好}}
每种输入条件覆盖四个REDS4序列的第14--99帧，共344个目标。第0--13帧属于开发检查，完全排除；模型v2冻结，不用新增测试结果调参。标准与人工受损输入分开评估。

标准输入：完整系统为{c['psnr']:.3f}~dB／{c['lpips']:.4f} LPIPS；BasicVSR++为{cp['psnr']:.3f}／{cp['lpips']:.4f}；旧融合为{co['psnr']:.3f}／{co['lpips']:.4f}。融合本身使LPIPS{lpips_cn}{abs(fusion['lpips_reduction_percent']):.2f}\%，PSNR变化{fusion['psnr_delta_db']:+.3f}~dB。

细节更锐利不等于更真实。要看它是否接近真值，是否改动文字、脸与结构，以及连续播放时是否稳定。下图使用固定同位置裁剪，五列依次是真值、旧融合、升级骨干、生成专家和完整融合。
\evidenceimage{{1}}{{core_comparison}}
主要收益要区分“骨干升级”和“融合本身”，不能把两者混为同一个改进。只有四个独立场景；序列聚类的LPIPS差值区间为$[{ci[0]:.5f},{ci[1]:.5f}]$，不能据大量相关像素宣称广泛泛化。
\clearpage
\section*{{2. 保护区和实际融合权重}}
下图红色是自动检测出的保护区域，不是人工真值标签。权重图显示生成专家实际参与程度，使用固定0--0.25色标；概率图显示门控的专家获益估计。
\evidenceimage{{1}}{{protection_weights}}
全部保留块在编码前验证保护区最大差为0。这表示“检测到的位置按规则保留骨干输出”，并不表示“所有真实文字、人脸都检测正确”。
\evidenceimage{{.8}}{{failure_detector}}
000/59的车轮被误判成人脸：这是实际失败案例，保留在结果中。检测错误可能导致不必要的保护，漏检也可能让应保护区域被改动。
\clearpage
\section*{{3. 像素风险与概率校准}}
\evidenceimage{{1}}{{risk_estimates}}
前两张图为预测的局部RGB均方误差风险，显示上限0.01；第三张为生成专家优于保真专家的概率估计。颜色鲜艳不代表预测准确。
\evidenceimage{{.95}}{{reliability_extension}}
可靠性曲线越接近虚线越好：例如模型说有80\%机会获益，实际同类样本也应约80\%获益。曲线只覆盖新增288帧，因为原56帧未保存分箱充分统计；不能将它标成全部344帧的全局ECE。

全部344帧的按样本数加权块平均ECE：标准{float(diagnostics['clean']['mean_block_ece']):.3f}、受损{float(diagnostics['stress']['mean_block_ece']):.3f}；Brier分数分别为{float(diagnostics['clean']['brier']):.3f}和{float(diagnostics['stress']['brier']):.3f}。像素和连续帧相关，独立场景仍只有四个。
始终把“生成专家获益”的概率预测为0，Brier为{float(diagnostics['clean']['zero_benefit_probability_brier']):.4f}／{float(diagnostics['stress']['zero_benefit_probability_brier']):.4f}。该基线不使用GT作决策；二元事件使其Brier恰好等于实测正例比例。判断概率模型是否有用，不能忽略这个简单对照。
开发校准样本的获益比例为{protocol['development_calibration_positive_fraction']*100:.1f}\%，与保留测试采样网格的{float(diagnostics['clean']['positive_fraction'])*100:.2f}\%／{float(diagnostics['stress']['positive_fraction'])*100:.2f}\%差异明显。这与跨域校准失效相符，但不构成对所有失效原因的证明。
\clearpage
\section*{{4. 失败案例与自录视频的用途}}
\evidenceimage{{1}}{{failure_paired}}
上行选取新增正常测试中融合相对骨干LPIPS差值最大的块；下行选取新增受损测试中完整系统LPIPS最高的块。选择规则明确记录，所有失败块均纳入总体分数。受损失败来自整个恢复流程与输入不匹配，不能把全部错误都归因于融合。
\evidenceimage{{1}}{{failure_phone}}
phone02第一列是原始手机观测，不是高清真值；后四列是预缩放输入的插值与模型结果。严重模糊可能只变成更锐利的错误轮廓，不能据此认为原细节被可靠找回。

你拍的清晰片段可检查模型有没有额外制造纹理或破坏原细节；故意模糊片段可作为压力测试。现有流程先缩到320×180，再升到1280×720，预缩放本身丢失了细节。它不能说明模型比原片更好，也不是直接把原始720p升到4K。
\clearpage
\section*{{5. 消融与适用条件}}
\evidenceimage{{1}}{{component_comparison}}
标准／受损条件分别报告PSNR和LPIPS；两种指标衡量不同方面，不以“看起来锐利”替代真值比较。

受损输入的完整融合LPIPS为{st['lpips']:.4f}，BasicVSR++为{sp['lpips']:.4f}，旧融合为{so['lpips']:.4f}。均匀混合在受损条件达到{su['lpips']:.4f}，但标准输入PSNR仅{cu['psnr']:.3f}~dB。组件结果不能证明存在全面胜出的组合。

空间指标按帧数加权；每序列末尾两帧块权重为2。成对时间指标排除分块边界，每种输入条件292个相邻帧对。保持相同协议比增加一个看起来好看的数字更重要。
\clearpage
\section*{{6. 全部场景与复现索引}}
\evidenceimage{{1}}{{core_all_scenes}}
四个序列第31帧使用固定位置裁剪，避免只展示单个有利场景。其余精确坐标、失败案例的指标选择规则和色标见\texttt{{selections.json}}。

完整数值：\path{{results/part3_complete/reds4_heldout344_v2/}}。

全部图表：\path{{results/part3_complete/visuals344/}}。

协议及复现命令：\path{{docs/HELDOUT344.md}}。正式英文报告保持课程页数要求，本文是便于核查图表的独立图解，不替代提交报告。
\end{{document}}
'''
    Path('report/evidence_zh.tex').write_text(pack,encoding='utf-8')
    if Path('results/wild_active.json').exists():
        import subprocess,sys
        subprocess.run([sys.executable,'scripts/update_wild_refresh_report.py','--update-report'],check=True)
    print('Updated both languages and the new held-out table; figures/metrics require final rendering checks.')


if __name__=='__main__':main()

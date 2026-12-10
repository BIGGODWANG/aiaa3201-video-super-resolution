from pathlib import Path
import json
root=Path('results/vimeo_tecogan_raw_v2');v=json.loads((root/'verification.json').read_text());m=v['new_metrics']
p=Path('PROJECT_STATUS.md');s=p.read_text(encoding='utf-8');start=s.index('- 2026-12-10用户明确要求修正版TecoGAN全Vimeo重评：');end=s.index('\n',start)
new=f"- 2026-12-10后台全量Vimeo重评完成：修正版TecoGAN全部7824片段/54768推理帧/7824中心GT，原值反馈、原AMP/权重/5帧预热/裁边4/AlexNet/FID。PSNR{float(m['psnr']):.6f}/SSIM{float(m['ssim']):.6f}/LPIPS{float(m['lpips']):.6f}/预测相邻LPIPS{float(m['tlpips_pred']):.6f}/FID{float(m['fid']):.6f}。全清单顺序/唯一性/有限指标/均值/FID各7824样本核对通过，详见results/vimeo_tecogan_raw_v2/verification.json。英中报告及图解已更新并后台编译、页面已渲染至tmp/vimeo_raw_v2_pdf_review；本次新版PDF尚待人工/模型视觉检查，不冒称已检查。旧成绩保留，无训练或受损实验。用户要求后台运行、停止周期进度播报。"
s=s[:start]+new+s[end:];p.write_text(s,encoding='utf-8')
p=Path('report/README.md');s=p.read_text(encoding='utf-8');s+='\nVimeo raw-state re-evaluation now covers all 7,824 center targets; verification is in results/vimeo_tecogan_raw_v2/verification.json. Updated PDFs have been compiled and rendered by the background job; visual review of this new revision remains pending.\n';p.write_text(s,encoding='utf-8')
print(new)

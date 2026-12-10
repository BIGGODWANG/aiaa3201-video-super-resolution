"""Replace candidate-state documentation only after actual local completion checks."""
from pathlib import Path
import json,shutil
def main():
    root=Path(__file__).resolve().parents[1];base=root/'results/mandatory_videos_complete'
    d=json.loads((base/'verification.json').read_text());assert d['complete'] and d['videos']==46944 and len(d['reds4_and_wild_full_decode_this_run'])==42
    fid=[json.loads((root/'results/part3_fid_complete'/(name+'.json')).read_text()) for name in ['vgg_hard_route_v2','vgg_hard_reds_val_v2']]
    assert [x['targets'] for x in fid]==[28,210] and all(x['complete'] for x in fid)
    text='''# 最终提交要求核对

依据：最新版 Project 1- video super-resolution（new）.pdf（第2、4、5页）与 project_AIAA3201_reminder.pdf（第6、7页），2026-12-10重新读取。本清单只在实际产物覆盖验证通过后生成。

| 要求 | 实际完成与证据 |
|---|---|
| Part 1：Bicubic、Lanczos、紧凑EDSR、简单时序基线 | 六方法主基准中的四基线；报告解释速度/质量及错误对齐；有完整输出 |
| Part 2：发布预训练EDVR/TecoGAN | 两指定模型、真实EDVR时间门控诊断；TecoGAN原值递归反馈修正、完整重评；保真/感知/时间取舍分析 |
| Part 3至少一方向：C | 固定BasicVSR++/TecoGAN、逐像素VGG分歧、原始/语义硬选择两对照；不做连续加权；28/210目标分开评估 |
| Wild必需数据 | 自录三段共998帧；六方法18个全长视频（每法998帧），原有方向、320x180输入、30fps；本轮全部完整解码 |
| REDS-sample必需数据 | REDS4四段400目标；六方法24个100帧视频；本轮全部完整解码 |
| Vimeo-LR必需数据 | 全部7824段，每段七帧，六方法46944个视频；每文件在原子导出前完整解码，汇总逐一核对SHA及方法/序列唯一性 |
| 额外数据 | 官方REDS validation全部30段各7帧，共210目标/180相邻对；不是完整3000帧；全部六基线及Part3对照 |
| PSNR/SSIM、LPIPS、FID、时间指标 | Part1/2均有；Part3原四指标加同FP32/掩码/裁边的全28/210目标FID，先复现每场景每方法原PSNR/SSIM |
| CVPR 6–8页正文、摘要末代码链接 | 英文正文8页＋参考1页，代码链接在摘要末；中文10页、图解8页为补充 |
| 指定文献、方法、实验图表、结论/局限/未来工作 | 21篇引用覆盖全部16篇指定文献；流程、同坐标放大、统一色标、34场景逐视频证据 |
| 可运行代码与README、来源与AI说明 | 当前src/scripts/tests、依赖、模型与数据来源、AI_USAGE及实质提示记录；13项VGG/硬选择/Teco定向测试通过 |
| 在线代码及大附件 | 仓库和final-2026-12-10 Release；发布后的实际公开状态、附件字节数/哈希见 release_verification.json 与最终在线核实记录 |

发布入口：https://github.com/BIGGODWANG/aiaa3201-video-super-resolution

附件入口：https://github.com/BIGGODWANG/aiaa3201-video-super-resolution/releases/tag/final-2026-12-10

按作者最新安排，Canvas只提交英文Report_EN.pdf，其他代码、指标、图片、完整处理视频、报告源码和复现掩码放GitHub及Release。本地候选ZIP不再作为最终提交入口。未替作者上传Canvas，也不再要求用户提供Canvas链接。

## 解释与限制

- 语义硬选择改善LPIPS和时间距离误差，但PSNR/SSIM和FID较差；不称全面胜出。分歧分数非校准概率，阈值几乎保留全部语义合格像素，未证明独立于语义的收益。未按测试结果重训或调阈值。
- FID采用全目标直接浮点重建输出，未用有损MP4或代表帧替代；28帧小样本且相关，不跨数据集比较分数大小。
- Vimeo仅中心GT，不虚构成对时间误差；Wild无配准GT，不虚构PSNR/SSIM/FID。REDS/Vimeo 24fps为演示假设，Wild沿用记录帧率。
- MC Dropout、方向A/B、重新训练GAN、arXiv均为未做或选做项；完成方向C已覆盖探索要求。人工受损继续暂停。
- 旧Real-ESRGAN融合及其历史实验不属于本版正文。原CSV保留补充方法行用于溯源，当前TecoGAN成绩以两个raw_v2独立目录为准。
- 最新版第2页的导航轨迹与navigation_results.zip用语与VSR不符；遵循第5页明确的处理视频要求及作者指定的Canvas仅交report方式，不虚构导航轨迹。
- Reminder所述4分钟录屏属于早期课堂展示，本轮未核实此前是否已交；遵守作者不再更新PPT/讲稿的要求，不另制录屏。原始数据与第三方下载权重使用引用来源，不重传；自训compact EDSR权重在复现附件。

实际视频范围、每文件SHA、完整解码记录、输入协议和FID复核均随Release提供。公开发布的最终状态以GitHub实际页面及远端核实为准，不把本地打包等同于发布。
'''
    (root/'docs/FINAL_SUBMISSION_AUDIT.md').write_text(text,encoding='utf-8')
    dest=root/'benchmarks/final/completion_exports';dest.mkdir(exist_ok=True)
    for name in ['verification.json','cpu_protocol.json','gpu_protocol.json']:shutil.copy2(base/name,dest/name)
    print('Requirement checklist replaced using completed coverage evidence.',flush=True)
if __name__=='__main__':main()

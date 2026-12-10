# 最终提交要求核对

核对日期：2026-12-10。依据原文件 Project 1- video super-resolution（new）.pdf（尤其第2、4、5页）和 project_AIAA3201_reminder.pdf（第6、7页）。本轮重新提取原文件，检查现有产物及 GitHub API；没有重跑训练或 benchmark。

**结论：实验和报告主线已完成，但尚不能宣布全部提交任务完成。当前打包为待补齐提交包。**

## 已完成的课程主线

| 要求 | 本轮核对到的证据 | 状态 |
|---|---|---|
| Part 1：Bicubic/Lanczos、紧凑EDSR、时序平均及速度/质量讨论 | 报告3/6节、REDS4/Vimeo/额外REDS六方法CSV及视频 | 已完成实验/报告 |
| Part 2：发布预训练EDVR与TecoGAN，分析运动对齐/时间注意力、保真/感知/时间取舍 | 报告4/6节、EDVR窗口诊断、修正TecoGAN原值反馈完整REDS4/Vimeo成绩 | 已完成实验/报告 |
| Part 3：至少一个方向；选择C逐像素不确定性与专家选择 | BasicVSR++/TecoGAN、VGG分歧与语义硬选择；REDS4 28目标＋额外210目标，四系统对照 | 已完成尝试及局限分析 |
| 自录Wild、REDS-sample、Vimeo-LR | 自录3段998帧、REDS4四段400目标、Vimeo全部7824中心GT | 已评估；视频交付范围见下文 |
| 额外数据以争取高分 | 官方REDS validation全部30段各7帧，共210目标/180相邻对；不是全部3000帧 | 已完成 |
| PSNR/SSIM、LPIPS、FID、时间指标及定性图 | Part1/2表含全部指标；Part3四指标；Vimeo仅中心GT、Wild无GT限制均说明 | Part1/2完成；Part3 FID未计算 |
| CVPR模板、正文6–8页、摘要末GitHub链接 | Report_EN.pdf正文8页＋参考1页，21篇引用覆盖全部16篇指定文献 | 已完成 |
| 方法、相关工作、表/图、结论/局限/未来工作 | 英文正文及34场景视觉证据 | 已完成 |
| README说明运行方法 | 本轮已改为当前硬选择路线，加入固定输出/旧缓存前置依赖和8段演示导出的说明 | 本地已更新，尚未发布 |

Part3的收益是LPIPS/时间距离误差下降，同时PSNR/SSIM下降；分歧阈值几乎保留全部语义合格像素，不能归因于独立有效的不确定性识别。课程要求是识别局限并尝试改进，不强制全面优于所有基线。MC Dropout、方向A/B、重新训练GAN、arXiv均不作为必做缺项。未恢复受损实验。

## 提交前必须处理或确认

1. **公开GitHub代码：未完成。** 本轮GitHub API明确返回 visibility=private。最新版代码/README也未推送。课程两份说明都要求公开GitHub；本地source_release_candidate.zip只是待发布快照，不等于公开发布。需要用户明确授权同步并公开仓库后再操作，当前未推送、未更改可见性。
2. **Vimeo全部处理视频：未齐。** EDVR与修正版TecoGAN均仅有8个演示MP4，而测试清单为7824段。其余Part1方法也仅8段演示。已完成所有片段的指标/推理，不等于保存所有处理视频；resume.pt仅保存聚合/特征统计，不保留全部逐帧预测。要求第5页写“submit the processed video files for all Mandatory Datasets”，按完整数据解释尚缺全段导出；若教师允许抽样需有明确依据。补齐需要推理导出，不能简单把现有CSV转成视频。
3. **Wild处理视频按方法不齐。** 当前报告三段均有EDVR/TecoGAN/对照视频，也有历史bicubic；未在当前标准目录找到Lanczos、时序平均、compact EDSR三方法的三段完整视频。若按每个已报告基线在每个必需视频都交付的严格标准，需要补齐；当前不能称六方法Wild视频全覆盖。
4. **Part3 FID覆盖：未完成。** 当前两组Part3均只计算PSNR/SSIM/LPIPS/时间误差，课程6.2将FID列为必需指标，未明确豁免Part3。若按所有改进方法也需FID理解，应补算同协议FID再更新报告；不能用Part2的AMP TecoGAN FID混入FP32专家实验，也不能用34张中心PNG冒充238帧分布。现有Part3仅保留代表PNG和有损MP4，需重建同协议输出才能严格补齐。
5. **Canvas提交：未执行。** reminder写12月11日23:59截止；应由用户核对当前Canvas任务、文件名和上传限制。未打开或上传Canvas。

## 原要求中的歧义

最新版第2页有“top-down / egocentric trajectories”和 navigation_results.zip，显然与VSR任务不一致；第5页另有明确处理视频要求。本包采用VSR处理视频，不虚构导航轨迹。最终文件名是否仍须 navigation_results.zip 应以Canvas为准。arXiv在提交清单与reminder均明确选做，虽流程段仍写上传，不作为必做缺项。

Reminder另提4分钟课堂展示录屏，这是早前课堂任务；本轮未发现对应最终录屏文件，亦未核实是否已交。遵守用户此前不再更新PPT/讲稿的要求，本轮不制作展示录屏。

## 本轮准备的文件

- delivery/submission_candidate.zip：最新PDF、GitHub链接、此核对清单、现有标准视频、全34场景图及指标/协议；明确非全项完成版，不包含原始代码、数据集和权重。
- delivery/source_release_candidate.zip：本地待公开代码快照，包含当前README、src/scripts/tests/configs及来源说明；用于后续同步GitHub，不作为Canvas的原始代码提交。
- delivery/video_inventory.csv：实际打包视频、帧数/尺寸/fps及文件SHA。
- delivery/package_verification.json：包内容CRC和文件SHA记录。

不要用旧的part2_review_bundle.zip或旧main_zh.pdf冒充最新报告；最新英文仅report/final/Report_EN.pdf。打包不代表上述缺项已解决。

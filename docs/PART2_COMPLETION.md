# Part 2 完成标准与交付范围

依据最新版课程要求第4页5.2节和第5页6节；2026-12-09本轮用打包运行时pypdf重新提取核对原PDF。

## 验收目标
- 发布预训练EDVR与TecoGAN的必需推理，不要求训练GAN。
- 同条件对照Part 1，报告PSNR、SSIM、LPIPS、FID及时间一致性，并讨论运动对齐、幻觉细节和保真/感知取舍。
- 标准输入覆盖REDS4、Vimeo与自录wild；无GT的wild不报成对恢复指标；Vimeo仅中心GT，不报GT时间误差。
- 提供处理视频和清晰视觉比较。数据范围与版本必须明确，不将8个展示片段称为全量Vimeo视频交付。

## 本轮执行
- `scripts/complete_part2_demos.py`：wild三段全部998帧，沿用旧manifest中的输入尺寸/方向/帧率；EDVR与修正版TecoGAN的FP32推理。EDVR导出分段保留两侧各2个真实上下文帧，不在内部分段边缘反射。TecoGAN完整片段保持原值递归、5帧对称预热，仅导出裁剪；流式输出与生产函数先做7帧精确一致检查。
- `results/part2_standard_v2/`：新版本目录，不覆盖历史结果。Vimeo原8展示片段重建TecoGAN演示；REDS4四段14–20帧作短对照。各视频逐帧解码验证帧数、尺寸、fps；中心PNG供无损细节检查。
- `scripts/run_tecogan_corrected_benchmark.py`：只更新TecoGAN的REDS4全部400帧，沿用原AMP/预热/权重/裁边4协议，原值反馈为本次修正因素；输出在`results/part2_tecogan_reds4_raw_v2/`，不再把新结果写回旧benchmark目录。FID读取同批导出PNG。速度统计受并行演示任务影响，不作为孤立效率比较。
- 原EDVR/Part 1与Vimeo全量成绩为历史结果，复用时写明来源；旧Vimeo TecoGAN为裁剪反馈版本，不标成新版本全量成绩。其8展示片段重建也不能替代7,824中心帧全量重评。

## 完成后检查
- 检查complete.json、comparison_checks.json和新全量CSV，不把脚本启动视为完成。
- 每个REDS4视频分别生成四指标条形图，标出0–99帧和逐帧对应GT；wild合成原始观察（非GT）/bicubic/EDVR/TecoGAN四宫格连续对照。
- 核对结果是否支持预期：EDVR相对Part 1改善；TecoGAN感知指标与PSNR的取舍。较低时间误差不等于无闪烁；若TecoGAN不优于EDVR则如实给出失败结论。

## 尚不能声称的事项
- 不声称已重新评估修正版TecoGAN的全部Vimeo 7,824中心帧。
- 不声称全部Vimeo 7,824片段的两模型MP4均已交付；当前展示范围为8片段。
- 正式报告PDF需要本轮更新后重新编译和视觉检查，才能称为同步完成。

## 本轮最终已核实

- 新增三个自拍视频EDVR/TecoGAN完整推理，共998帧；6个模型视频与3个四宫格对照均逐帧解码检查。输入/方向/帧率沿用旧manifest；无GT，不报成对恢复准确率。
- 8个Vimeo展示片段已重建修正版TecoGAN；旧EDVR、Bicubic、Compact EDSR演示复用。Vimeo全量7,824中心帧成绩仍是历史版本，不能称为修正版全量成绩，视频展示也仅覆盖8片段。
- 修正版TecoGAN完成REDS4全部400帧、四视频连续推理和四段完整MP4。指标：PSNR22.028416、SSIM0.624853、LPIPS0.184454、时间LPIPS误差0.00949950、FID14.093511。保留历史AMP/权重/五帧预热/裁边4，唯一推理修正为原值反馈；FID以新导出PNG计算。并行任务影响计时，不用于速度比较。
- EDVR相对Part 1紧凑EDSR提高约3.592dB、LPIPS从0.391949降至0.198813，符合多帧恢复相对基线改善的预期。TecoGAN比EDVR的LPIPS低约7.22%，但PSNR低约8.374dB，FID更差，时间误差略高。只能说感知指标存在取舍，不能说同时更准、更稳定。
- 自拍/键盘/植物的预测相邻LPIPS（EDVR/TecoGAN）：0.002107/0.002048、0.027716/0.027837、0.007043/0.007088。无GT，受运动/压缩/平滑影响，不作准确率排名。详见wild_adjacent_lpips.csv和wild_metric_protocol.json。
- 英中报告PDF均已编译并逐页渲染检查；英文8页正文+1页参考，中文12页。Part 2单独列必做模型并补标准输入定性图，历史Vimeo/受损/融合成绩明确版本，未重跑受损。
- 定向EDVR/TecoGAN测试8项通过。没有训练或推送；PPT/讲稿未改。图解PDF仍是历史版本。

本包为当前标准输入评审包，非全部7,824 Vimeo片段的完整视频交付包。若要求逐段提交全部Vimeo输出，该项尚未完成；修正版TecoGAN全Vimeo重评也尚未进行。

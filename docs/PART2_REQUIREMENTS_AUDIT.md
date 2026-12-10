# Part 2 要求核对

核对日期：2026-12-09。依据项目根目录最新版 `Project 1- video super-resolution（new）.pdf` 第4页5.2节；本轮重新提取并查看原页，未重跑完整基准。

## 必做与扩展

- Part 2指定EDVR和TecoGAN，使用发布的预训练权重推理。训练、微调以及训练GAN均非必做。
- 需与Part 1对照，讨论保真、感知和时间稳定性；结合PSNR、SSIM、LPIPS及时间指标解释幻觉细节等问题。
- BasicVSR、Real-ESRGAN是补充比较，不能替代TecoGAN。Real-ESRGAN在第3页代码熟悉示例中出现，但不属于5.2节指定的两种方法。
- Part 3方向C允许泛指的生成专家；可用Real-ESRGAN开展扩展，但不能据此取代Part 2要求。

## 本轮检查到的现有覆盖

- `src/vsr_project/tecogan.py`及官方TensorFlow权重转换代码已存在，并非未实现TecoGAN。
- REDS4的EDVR逐序列CSV有4行，共400帧。TecoGAN汇总行有400帧记录，独立记录位于 `results/tecogan_benchmark/`；不能因主逐序列CSV没有TecoGAN就称其未做。
- Vimeo逐序列CSV中EDVR和TecoGAN各7824行，每段评估一个有GT的中心帧；不代表7824段都有连续GT。
- 最新自拍视频 `results/wild_refresh/unpaired_metrics.csv`只有bicubic、BasicVSR++、Real-ESRGAN、full_system，未包含EDVR/TecoGAN。旧自拍视频及所有必交演示视频的覆盖仍需核对，不能宣布必做材料齐全。
- 英中报告有TecoGAN方法与结果，但把它描述为替换Real-ESRGAN的补充对照；应将EDVR/TecoGAN放回Part 2主线，BasicVSR/Real-ESRGAN单列扩展。本次续接已修改并重新编译英中报告PDF，逐页渲染检查完成。

## 复现正确性与待办

- 本轮重跑转换组件检查：生成器/FNet相对TensorFlow的最大绝对差约1.49e-6/3.46e-6；这不是完整官方推理管线的端到端等价证明。
- 发现项目把裁剪到[0,1]的SR传给下一帧，而官方实现传未裁剪的递归状态、仅保存时裁剪。审计当时未改生产代码；本次续接已修正并完成400帧标准REDS4重评。
- 已完成固定REDS4四段14–20帧共28帧的单因素反馈检查：裁剪/未裁剪状态LPIPS为0.174407/0.174411，时间误差0.009649/0.009643，均值差很小，未反转该样本排名。记录见 `results/tecogan_implementation_audit/`；不能外推为完整400帧重跑。
- 后续优先核对并规范TecoGAN推理、补齐指定数据/演示覆盖、纠正报告主次。暂停新增Real-ESRGAN路由训练，不自动启动全量基准或人工受损实验。

## 本次续接核实与修正（2026-12-09）

- 生产推理已修正：未裁剪生成结果传给下一帧，仅裁剪导出图像。未改权重、预热、精度或训练规则。定向测试6项通过，包括有/无预热的原值反馈、导出范围及帧顺序回归。旧审计脚本现将裁剪反馈显式作为历史对照，生产结果与原值反馈比较；原审计产物不覆盖。
- 定向文件核查及首帧解码：Vimeo demos的EDVR/TecoGAN各8个MP4；REDS4 sequences的EDVR有4个MP4，TecoGAN未找到同名MP4（不能据此推断无PNG或无成绩）。phone_full、wild_refresh、wild_bus中两种方法均未找到同名MP4。结果见results/tecogan_implementation_audit/demo_coverage_20261209.json；这不是完整解码、视觉质量或全项目交付审计。
- 英中报告源码已把EDVR/TecoGAN置于必做主线，BasicVSR/Real-ESRGAN移至扩展小节，并明确旧全量TecoGAN成绩/演示未随递归修正更新。PDF未重新编译，图解未修改，新增路由实验未纳入。
- 待办：补齐标准输入自拍视频两指定模型、生成修正版本TecoGAN演示；明确最终评估版本后再安排必要全量重评；编译并检查英中报告。无训练、无受损实验、无全量基准启动。

## 本次最终结果

- 新增三个自拍视频EDVR/TecoGAN完整推理，共998帧；6个模型视频与3个四宫格对照均逐帧解码检查。输入/方向/帧率沿用旧manifest；无GT，不报成对恢复准确率。
- 8个Vimeo展示片段已重建修正版TecoGAN；旧EDVR、Bicubic、Compact EDSR演示复用。Vimeo全量7,824中心帧成绩仍是历史版本，不能称为修正版全量成绩，视频展示也仅覆盖8片段。
- 修正版TecoGAN完成REDS4全部400帧、四视频连续推理和四段完整MP4。指标：PSNR22.028416、SSIM0.624853、LPIPS0.184454、时间LPIPS误差0.00949950、FID14.093511。保留历史AMP/权重/五帧预热/裁边4，唯一推理修正为原值反馈；FID以新导出PNG计算。并行任务影响计时，不用于速度比较。
- EDVR相对Part 1紧凑EDSR提高约3.592dB、LPIPS从0.391949降至0.198813，符合多帧恢复相对基线改善的预期。TecoGAN比EDVR的LPIPS低约7.22%，但PSNR低约8.374dB，FID更差，时间误差略高。只能说感知指标存在取舍，不能说同时更准、更稳定。
- 自拍/键盘/植物的预测相邻LPIPS（EDVR/TecoGAN）：0.002107/0.002048、0.027716/0.027837、0.007043/0.007088。无GT，受运动/压缩/平滑影响，不作准确率排名。详见wild_adjacent_lpips.csv和wild_metric_protocol.json。
- 英中报告PDF均已编译并逐页渲染检查；英文8页正文+1页参考，中文12页。Part 2单独列必做模型并补标准输入定性图，历史Vimeo/受损/融合成绩明确版本，未重跑受损。
- 定向EDVR/TecoGAN测试8项通过。没有训练或推送；PPT/讲稿未改。图解PDF仍是历史版本。

本包为当前标准输入评审包，非全部7,824 Vimeo片段的完整视频交付包。若要求逐段提交全部Vimeo输出，该项尚未完成；修正版TecoGAN全Vimeo重评也尚未进行。

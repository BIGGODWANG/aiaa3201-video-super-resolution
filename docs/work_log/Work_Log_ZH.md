# 工作日志
视频超分辨率项目

仅记录尝试、结果和决策，已排除修改report的过程。按探索过程的先后顺序整理。图按首次出现归入对应步骤，相同图不重复；45张可恢复实验原图全部收录，原分辨率文件随文保留。

## 01　复盘已有344帧保留测试

先梳理旧系统的基础：每条件344帧的已有检查显示，换成BasicVSR++带来的收益大于融合本身。正常输入融合LPIPS约改善0.41%，证据不够稳健；这不是当天重新训练出的成绩。

## 02　确认文字、人脸和人物保护机制

说明并检查检测保护区：PP-OCRv3找文字、YuNet找人脸、SegFormer找人物，融合后仍强制保留BasicVSR++。保护仅适用于检测到的位置；车轮误检说明检测也会出错。

## 03　调整真实视频检查素材

决定用已有自拍视频、键盘和植物检查人脸、字符及纹理。旧夜景保留为失败样例，不再作为主要展示；避免通过变焦刻意制造严重模糊。

## 04　重新处理三段Wild视频

三段共998帧，键盘方向修正后重新处理，并记录完整视频检查。发现头发、叶片仍可能出现波纹；保护机制不能修复保真骨干自身的错误。

## 05　重新分析融合为什么没有明显收益

把问题分为专家互补不足、输入退化不匹配、门控泛化弱和规则过于保守。明确两个超分专家是冻结预训练模型，训练的是小门控，不是重训大模型。

## 06　检查像素误差能否相互抵消

制作互补性分析图，验证较差专家也可能在局部帮助较好专家。决定不能仅凭单模型平均分落后就否定融合，但也不能把存在可混合像素当作可部署选区。

![图01](figures/01_oracle_development_psnr_complementarity.png)

## 07　比较BasicVSR与TecoGAN的固定比例

在112帧开发材料上比较生成权重1与0.5，区分方向正确、过冲和方向错误。固定0.5可减少部分过冲，但这些是开发分析，不能当作独立课程测试结论。

## 08　审计旧门控的实际选区与损益

在正常/受损各56帧上，追踪选中比例、变好/变差像素及收益损失。正常输入选中位置中约45.18%变好、47.94%变差；决定不再只看是否选了某类物体。

![图02](figures/02_gate_audit_heldout56_selection_and_error_budget.png)

## 09　画应该选区与实际选区的对照

把有机会、误选、漏选和被规则禁止的区域分开画，直观看到白名单和门控各自漏掉了什么。此阶段仍有历史受损图，后续明确暂停。

![图03](figures/03_selection_comparison_clean_comparison_zh.png)

![图04](figures/04_selection_comparison_stress_comparison_zh.png)

## 10　把同一问题改用四项指标来画

新增PSNR、SSIM、LPIPS和时间误差的局部变化图。发现像素误差图的细碎分布，并不能否定感知指标存在成片收益区域；也不能把绿色面积直接当作净收益。

![图05](figures/05_local_metric_maps_clean_metrics_zh.png)

![图06](figures/06_local_metric_maps_stress_metrics_zh.png)

## 11　决定先放下旧的平方误差门控

旧门控主要按局部像素误差训练，却被期待改善LPIPS与时间表现，目标不一致。决定以这两个目标重新审视选区，同时完整报告PSNR/SSIM代价。

## 12　讨论无参考选区信号

提出无参考质量评分加运动检查的候选路线，并强调先验证信号与真实收益是否相关。这只是讨论方案，没有作为已完成实验证据。

## 13　对比两种候选最优权重与旧门控

统一0–1色标，分别画GT下局部LPIPS候选、时间候选、旧门控原始权重和最终权重。看到门控在应用白名单之前已偏小，因此不能把问题全部归咎于白名单。

![图07](figures/07_perceptual_weight_oracles_clean_weights_zh.png)

![图08](figures/08_perceptual_weight_oracles_stress_weights_zh.png)

## 14　检查新图块路由的漏选与误选

船舶场景69块存在联合机会却只选2块，城市场景却明显误选。决定统一抬高权重不能同时解决漏选和误选；Bus时间网络全给0但固定0.5能改善，暴露跨场景判断失败。

![图09](figures/09_selection_audit_container_0_clean.png)

![图10](figures/10_selection_audit_city_0_clean.png)

## 15　尝试两个独立指标网络再平均

按用户方案，让LPIPS与时间网络各自学习，最后严格取权重均值。各训练1500步；Akiyo/Bus补充检查有收益，但未稳定超过打乱空间位置的对照，因此没有替换正式系统。

![图11](figures/11_unseen_evaluation_bus_clean_weights_zh.png)

## 16　固定六组四指标的展示口径

保真专家、固定0.5、Real-ESRGAN、LPIPS网、时间网、两网均值六组全部展示。补齐PSNR/SSIM不等于把它们加入训练损失；所有权重使用共同色标。

![图12](figures/12_six_way_report_all_clean_table.png)

![图13](figures/13_six_way_report_all_stress_table.png)

![图14](figures/14_weights_akiyo_0_clean.png)

![图15](figures/15_weights_bus_0_clean.png)

## 17　把主要对比转回课程REDS4

四段各14帧，共56帧，补齐六组四指标。正常输入的双网均值仍未稳定胜过固定0.5；CIF只保留作补充检查，不拿不同数据集混排优劣。

![图16](figures/16_reds4_six_way56_all_clean_bars.png)

![图17](figures/17_reds4_six_way56_all_stress_bars.png)

![图18](figures/18_weights_000_14_clean.png)

## 18　暂停人工受损实验

核对说明后确认额外模糊、噪声、JPEG不是课程必做。决定以后只推进标准输入，已有受损结果保留记录，不再用受损改善掩盖正常输入的不足。

## 19　改成逐视频条形图和答案/预测图

每个视频分别展示，注明指标帧范围及参考帧。上排放GT候选答案与答案均值，下排放两网络预测与预测均值；答案均值不称为共同最优。

![图19](figures/19_bars_000_clean.png)

![图20](figures/20_weights_000_clean.png)

![图21](figures/21_bars_011_clean.png)

![图22](figures/22_weights_011_clean.png)

![图23](figures/23_bars_015_clean.png)

![图24](figures/24_weights_015_clean.png)

![图25](figures/25_bars_020_clean.png)

![图26](figures/26_weights_020_clean.png)

## 20　把每视频指标与权重拼为一张图

按用户要求把两部分合并，便于同时放大查看。统一配色和色标，不再用固定0/0.5/1占据权重图版面；这些可视化作为阶段成果保留。

![图27](figures/27_combined_000_clean_combined.png)

![图28](figures/28_combined_011_clean_combined.png)

![图29](figures/29_combined_015_clean_combined.png)

![图30](figures/30_combined_020_clean_combined.png)

## 21　尝试REDS逐像素双网络并检查训练答案

使用24个训练视频、6个验证视频和七帧片段，候选比例为0、0.1直到1。初版学习11档收益后选择比例，PixelShuffle输出出现格点；核对原数组后确认是预测问题，不是画图造成。

![图31](figures/31_training_samples_001_crop0_targets.png)

![图32](figures/32_training_samples_009_crop0_targets.png)

## 22　改成直接监督参考权重

取消格点式输出，两个独立小U-Net直接回归GT参考权重；先做单样本拟合诊断，正式各训练1600步。REDS4四段28帧检查，LPIPS网为0.143957，优于PP的0.156213；但时间网及双网均值没有稳定达标。

![图33](figures/33_reds4_check28_000_combined.png)

![图34](figures/34_reds4_check28_011_combined.png)

![图35](figures/35_reds4_check28_015_combined.png)

![图36](figures/36_reds4_check28_020_combined.png)

## 23　尝试强调高权重区域并诊断常数退化

针对预测偏浅、天空漏判，尝试高标签加罚、梯度/边界约束与时间上下文等改动，并做常数最优解诊断。该阶段多因素交织，不能归因于单一改动；后来决定时间网络暂停。

## 24　尝试同图高低权重对比监督

v3先在4个裁剪上拟合，再做全训练集更新，并改变梯度累积和选模方式。图的对比度恢复，但位置仍错；28帧LPIPS为0.153358，差于原直接监督网0.143957，故不替换。

![图37](figures/37_reds4_check28_000_lpips_before_after.png)

![图38](figures/38_reds4_check28_000_combined.png)

![图39](figures/39_reds4_check28_011_combined.png)

![图40](figures/40_reds4_check28_015_combined.png)

![图41](figures/41_reds4_check28_020_combined.png)

## 25　明确回到单因素对照

复核发现此前同时改过损失、学习率、梯度累积、预拟合和选模规则，难以解释原因。决定以直接监督原版为基线，一次只改一个因素。

## 26　只对高参考权重位置加重惩罚

只加归一化(1+2×参考权重)的SmoothL1，其余结构、种子、顺序、学习率与1600步预算保持。验证LPIPS由0.16168到0.15563，但REDS4从0.14396变成0.15068；权重整体抬高且误选增加，继续保留原版。

![图42](figures/42_reds4_check28_000_review.png)

![图43](figures/43_reds4_check28_011_review.png)

![图44](figures/44_reds4_check28_015_review.png)

![图45](figures/45_reds4_check28_020_review.png)

## 27　暂停继续加训，回查监督答案

决定先查参考权重是否稳定且有区分度，不再盲目增加训练。进一步说明局部LPIPS有邻域重叠，逐位置最优权重拼接后不保证整图最优。

## 28　保留最初可视化揭示的研究机会

重新看有成片绿色收益区的图：局部互补机会仍有依据，失败的是当前无GT识别这些位置的能力。决定保留好看的对照图和失败记录，不把图更深、更锐利当作有效改善。

## 29　核对Real-ESRGAN实现与专家匹配

相同权重下核对官方RRDB整帧输出，所查5输入完全一致。整帧相较原分块仅小幅改变LPIPS，不足以反转排名；优先怀疑专家与干净bicubic任务不匹配，而不是直接认定实现错误。

## 30　把后续重点转回课程指定两模型

重新确认Part2必做是EDVR与TecoGAN，训练/微调选做。决定暂停新的Real-ESRGAN融合训练，优先核对TecoGAN递归反馈与必需推理覆盖；后续补齐结果不计为本阶段已完成训练。

## 资料与图片保留情况

依据本项目主对话及分支对话、PROJECT_STATUS和本地归档的训练记录整理。两个原始粘贴截图的临时文件已失效，未补造；相关项目实验图仍在上述45张中保留。完整来源路径和校验值见配图索引.json。本日志仅保存在本地，不混入GitHub最终代码目录。
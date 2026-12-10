# AI prompt record

This record contains substantive user prompts from the project conversation. Entries are quoted excerpts rather than an export of every conversational message.

| ID | User prompt | Purpose |
|---|---|---|
| 1 | 那继续全向评估。 | Broaden evaluation. |
| 2 | 先进行报告修改，再教我怎么搞自录视频。reds-sample你自己确认一下。 | Report and real-video preparation. |
| 3 | 核对一下要求文件，看看是否有一些，必做，选做，推荐做的东西，做了能拿高分的，还有part3还有几个尝试方向。 | Requirements review. |
| 4 | 做一个完整的，做出成果来，现在是失败的。 | Complete the Part 3 implementation and evidence. |
| 5 | 好的，你完成一下补齐7篇指定论文的综述与引用。这个怎么说。 | Literature coverage and citations. |
| 6 | 把report翻译成中文办给我看看。 | Chinese reading edition. |
| 7 | 放了六个视频。但是不知道是否可行。有一个比较清晰。有几个是我把手机放大倍数来让它模糊一些。然后你评估一下，反正你看着办，把这个部分搞完。 | Process and evaluate original phone recordings. |
| 8 | 将新系统保留测试扩展到344帧。制作核心对比图、保护区／权重图和失败案例，整合报告。但是我自己拍的那些视频是要做什么，感觉效果不太好，怎样效果算好呢？ | Reserved evaluation, figures and interpretation. |
| 9 | 相关工作是否可以缩短一些。毕竟这个只是一个综述不是重点。 | Shorten background discussion. |
| 10 | report里面方法部分要求：Explain the technical roadmaps in your own words。现在的方法有很多公式，我都看不懂，你可以尝试用我的口吻介绍 | Explain the method in plain language. |
| 11 | 不要把老师提供写进报告。 | Neutral dataset wording. |
| 12 | 检查report，不要出现这种中间性的注释文字，我们做的是最终版。包括github上的文件也检查一下。这种文字写在项目进度文件里面就行。 | Remove editorial to-dos from reader-facing material. |

AI assistance covered code development and debugging, experiment orchestration, literature organization, plotting, translation and prose editing. Numerical claims are based on experiment artifacts; AI-generated suggestions are not experimental evidence. Model and dataset sources are attributed separately in THIRD_PARTY.md and the report bibliography.

## Final hard-selection and submission work (2026-12-10)

- “重新尝试做part3里面的方向C，因为我们已经有basicVSR++了。” Model-disagreement proposal: compare frozen BasicVSR++/TecoGAN intermediate VGG features as an uncertainty proxy.
- “根据文件里面所说我们是要设计不确定系统，不确定的地方用tecogan，不需要线性加权的融合” — implement pixel-wise expert selection rather than continuous output averaging.
- “你可以做一个逐像素不确定性的图，作为视觉” — visualize disagreement and Boolean selectors with shared scales.
- “还有两个指标呢”“你可以在更多数据上验证一下”“只要有改善就是好的” — report all four metrics and extend the fixed protocol to additional clips while retaining fidelity costs.
- “Clean and aesthetic visualizations … flowcharts … zoom-in patches” / “按照方案做吧” — prepare same-coordinate patches, pipeline and per-video evidence.
- “把最新的这些工作，加到report里面。完成最终版的report。” — integrate the final method and latest verified measurements.
- “你把图放第七页的下面，第八点放下一页啊” — adjust English page 7 and start Section 8 on page 8.
- “检查项目要求文件，看看我们是不是已经完成所有任务，准备最终打包” / “需要补齐你就补齐啊” — audit and complete missing video exports and same-protocol metrics.
- “交report就好了，其它全部放git上面吧” — prepare the report for Canvas and publish code, results and video release assets on GitHub.

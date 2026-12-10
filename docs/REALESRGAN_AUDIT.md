# Real-ESRGAN质量与实现核对（2026-12-09）

本轮不训练、不修改生产推理代码或旧缓存。目的是区分专家是否真的更好与是否实现有误，不能默认“GAN/感知专家”的LPIPS更强。

## 本轮直接核实

- 权重是项目所记录的官方RealESRGAN_x4plus EMA文件，SHA256 `4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1`，文件只含`params_ema`。本轮与项目既有官方来源记录匹配，未重新下载64MB权重独立核对发布资产。
- Spandrel识别为三通道RGB、×4 RRDBNet。下载、阅读官方BasicSR结构源码，SHA `6aa8eb3f77e918b90eeff4ebfaf8745abe0c40eb8fcc03abbc1928693d70ab58`。为避免安装BasicSR，仅替换注册/初始化/组层依赖，forward未改；严格加载全部EMA参数，初始化数值不参与推理。
- 对训练001的64×64 LR裁剪以及REDS4四视频第14帧320×180输入做FP32整帧输出核对，官方结构与Spandrel输出最大差、平均差全部0。本轮没有发现模型权重解析/结构前向错误。输入RGB0..1与官方BGR文件转RGB再归一化相符；比较连续输出，未把官方PNG量化当成不同模型。
- 现有项目默认tile256/overlap16采用重叠块输出平均，无外部halo。官方CLI默认tile0/pre_pad0为整帧；其分块模式采用halo并裁掉块边缘。这是工程差异，不是本轮已修复的项目变更。当前320×180末块回移使实际重叠可能大于16。

## 固定28帧实现对照

相同REDS4 000/011/015/020的14–20帧，RGB×4、HR裁边4、FP32。两种Real本轮重算；BasicVSR++复用原相同28帧对照，不冒称本轮重新推理PP。项目原分块Real的四指标复现误差<1e-5。

BasicVSR++ LPIPS0.156213/时间LPIPS误差0.010376。Real项目分块0.195885/0.004286；Real官方结构整帧0.195268/0.004315。整帧比当前分块LPIPS只改善约0.315%，仍差PP约25%。PSNR/SSIM整帧24.04644/0.708352，亦未接近PP31.56198/0.895595。不能把整体落后归因于分块，也不能说Real的空间感知指标整体更强。

分块并非没有影响：四视频RGB平均绝对差约0.00083–0.00148，单像素通道最大差约0.285–0.429，局部边界可能明显。后续如规范分块，应独立版本化评估，不静默混入旧基准/路由标签。尚未证明这些分块边界与路由权重图外框为同一原因。

新路由的全部训练/验证LR裁剪为64×64，未触发分块；因此路由训练失败不能用320×180分块差异解释。Vimeo64×112也不触发分块。

## 跨数据结果与时间指标解释

以下为本轮读取的历史CSV，未重跑：REDS4旧400帧BasicVSR（不是++）LPIPS0.172642/时间误差0.010233，Real0.210686/0.007988；Vimeo7824段中心帧BasicVSR LPIPS0.105193，Real0.168282。Vimeo没有连续GT，无法比较有GT的时间误差。6段REDS路由验证裁剪PP LPIPS0.163143/时间0.013376，Real0.166681/0.014237，两者都略差。

本项目时间误差是`mean(abs(LPIPS(pred_t,pred_prev)-LPIPS(gt_t,gt_prev)))`。较小仅表示相邻变化距离更像GT，不能单独证明结构随运动一致、无闪烁或逐帧感知更准。Real_x4plus是单图网络，我们逐帧独立运行，没有视频传播/光流/时序训练。旧400帧Real相邻距离0.239652、GT0.235534，比BasicVSR0.225542更接近GT；不能把其误差更低直接称“更稳定”。

Real-ESRGAN原论文针对复杂真实盲退化，用高阶合成退化训练；我们标准REDS是干净bicubic输入，PP又在REDS预训练。任务/退化匹配是合理解释，尚未经本轮换训练域/模型的因果对照证明。局部仍有互补收益，不等于全图指标优于PP。

结论：不能再默认Real是LPIPS/时间都更强的专家。模型加载/前向在所查输入正确，分块有工程差异但非当前整体LPIPS差距主因；更应先验证专家在目标数据的互补性，再决定后续路由工作。

## 产物与来源

入口 `scripts/audit_realesrgan_implementation.py`；原始官方结构快照 `tmp/realesrgan_audit/official_rrdbnet_arch.py`。结果 `results/realesrgan_implementation_audit/` 含协议、12条四指标/时间距离记录、差异与parity摘要、四视频各自的三方法条形图和代表帧。000图已视觉核查。两专家/路由权重、数据缓存、正式报告及Git远端未变。

- [官方模型选择与配置](https://github.com/xinntao/Real-ESRGAN/blob/master/inference_realesrgan.py)
- [官方推理辅助代码](https://github.com/xinntao/Real-ESRGAN/blob/master/realesrgan/utils.py)
- [官方RRDB结构](https://github.com/XPixelGroup/BasicSR/blob/master/basicsr/archs/rrdbnet_arch.py)
- [Real-ESRGAN论文](https://arxiv.org/abs/2107.10833)

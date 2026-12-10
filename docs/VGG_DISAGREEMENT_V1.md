# VGG特征分歧融合：BasicVSR++ / TecoGAN

用户指定方案一，首版只改变路由信号，不训练任何网络。正式报告仍保持Part1/2范围。

## 固定实现
- 同一标准LR连续片段分别经发布权重BasicVSR++与官方转换TecoGAN，两个专家均冻结、FP32推理。TecoGAN使用原值递归反馈与5帧对称预热。
- VGG16 ImageNet1K V1，冻结到relu3_3（features索引0–15），RGB先按ImageNet均值/标准差归一化。官方权重下载校验哈希，保存provenance.json。
- 每个特征位置沿通道L2归一化，D=0.5×sum((normalize(A)-normalize(B))²)，裁到0–1；非零向量时等价于1−cosine，两边均为零时D=0。ReLU后的特征非负。
- 特征网格距离双线性上采样到HR分辨率（align_corners=False），再取alpha=D/(D+0.1)。tau=0.1在查看测试成绩前固定，不按GT选阈值；D=0时alpha=0，D=0.1时alpha=0.5，D=1时alpha约0.909。
- 输出=(1−alpha)×BasicVSR++ + alpha×TecoGAN。权重大表示更偏向TecoGAN；不对每帧做min-max归一化，避免将几乎一致的片段也强制拉满。
- 逐帧计算，不加语义掩码、检测保护、时间平滑、学习式权重或额外损失；只验证用户优先指定的分歧方案。检测保护或平滑若后续添加，应作为独立对照因素。

## 解释边界
该图是模型分歧启发式，不是校准错误概率。VGG特征距离具有邻域感受野，上采样后可逐HR像素路由，但并非独立RGB像素误差。分歧大可能源于TecoGAN产生错误，因此高分给生成模型是待验证假设，不保证改善，也不保证文字/人脸受保护。

## 首轮验证
固定REDS4 000/011/015/020各14–20帧，共28目标、24相邻对。两专家在本轮从相同LR重算，不复用不同版本专家缓存。四对照为纯BasicVSR++、全图固定0.5、纯TecoGAN与VGG分歧融合；旧LPIPS/时间路由针对另一专家组合训练，不直接搬来充当此新组合的控制组。

统一RGB四倍、HR裁边4，报告PSNR、SSIM、AlexNet LPIPS、预测/GT相邻LPIPS距离差。GT只进指标，权重生成不见GT。逐视频图将七帧指标和第17帧GT/专家/融合/距离/权重放在同一图，距离与权重均用0–1色标；28帧检查不冒充全400帧或泛化结论。

入口：scripts/prepare_vgg_disagreement.py；scripts/evaluate_vgg_disagreement.py。
输出：results/vgg_disagreement_v1/，maps.npz保存距离与权重。
测试：tests/test_vgg_disagreement.py的4项通过，覆盖一致/零特征、对称距离、权重单调方向、冻结和凸混合。

## 首轮结果（2026-12-10，本轮核实）

四段28帧完成；4项测试通过，20个7帧视频完整解码；全部权重逐元素与固定公式核对，范围/有限值通过。平均TecoGAN权重0.742748，约94.87%位置权重大于0.5。

纯BasicVSR++：PSNR31.561981，SSIM0.895595，LPIPS0.156213，时间误差0.010376。
VGG融合：PSNR24.012634，SSIM0.719218，LPIPS0.184384，时间误差0.006226。

本固定映射偏向TecoGAN，空间保真/LPIPS均恶化，仅时间距离误差降低；不代表无闪烁。不能宣称方案成功，也不能仅凭这一映射否定所有分歧路由。未据测试成绩调tau/层数或叠加其他因素，报告未改。

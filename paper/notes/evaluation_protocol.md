# 实验与评测协议（2026-12-01）

## 数据与权重选择

实现标识 `reca-sam3-paper-ablation-v1`。RemoteCLIP中间层配置、提取与缓存已删除；默认Full设计不变，十个训练变体和一个评测基线已提供代码与配置。

DLRSD 官方 5601 张训练图像用于适配，1401 张验证图像用于源域评测。LoveDA 七类验证用于 checkpoint 选择，是开发域。其余 iSAID、Potsdam、Vaihingen、UAVid、UDD5、VDD 及 OpenEarthMap 为目标域。消融展示 LoveDA、Potsdam、Vaihingen、OpenEarthMap；LoveDA 不作为独立目标域证据。

每个变体在相同预算内按 LoveDA 七类 mIoU 选一份权重，用于该种子的全部域及不同表格。主模型只训练一次，在主表、核心消融、图文微调与逐类图中复用同一选择。禁止逐目标数据集挑最佳 checkpoint。

## 十个训练变体

| 优先级 | ID | 变体 |
| --- | --- | --- |
| 1 | full | 当前主模型：两端 attention 微调、完整提示交互、共享三尺度窗口、score embedding、蒸馏 |
| 2 | self_only | 每个展开提示只关注自身，严格对角屏蔽，连同类同义提示也不互看 |
| 3 | no_remoteclip_guidance | 两类注意力均不拼接 score embedding；移除无效 RemoteCLIP 路径，保留 SAM3 FPN 指导 |
| 4 | no_intra | 每块跳过全部类内注意力；保留类间和 SDF |
| 5 | single_scale | 仅36×36上的一次12×12普通窗口；无尺度融合，直接残差 |
| 6 | unshared_windows | 保留三尺度和Softmax融合，窗口参数每层三套独立学习 |
| 7 | frozen_remoteclip | RemoteCLIP 图像与文本两端冻结 |
| 8 | image_only | 仅图像 attention 微调，文本冻结 |
| 9 | text_only | 仅文本 attention 微调，图像冻结 |
| 10 | no_distillation | 蒸馏权重0，跳过教师解码 |

图文微调表的 attention/attention 行即 Full；四组合不额外增加一个 Full。没有移位窗口或中间层引导消融。训练预算统一 batch 4、10000步、基础LR 1e-4、RemoteCLIP倍率0.01、500步预热与9500步相对余弦、梯度裁剪0.01。各消融外的增强、损失及融合保持相同。

首轮按当前默认 seed 42 开展；正式多种子集合仍需预先锁定，各变体使用相同集合。单种子不写标准差，多种子使用样本标准差。历史83份seed42评测JSON及校验清单保留于data/native_results/；当前定量输入为下述93条最新CSV汇总。

## 精度比较中的 Semantic-only 基线

仅保留 `semantic_only`，使用原始 SAM 3 权重，training-free、step 0，直接输出原始语义概率。已有文献行继续作为原设置参考，不自动安排其本地训练。

## 标签与推理

全部配置类别参与前向，背景／clutter不再排除。原始标签转换与类别空间保持现有配置：LoveDA原始1..7转为0..6，原始0转255。Potsdam/Vaihingen道路同义提示、VDD屋顶同义提示均固定，所有变体采用一致提示。合并同义提示后过滤；各数据集阈值保持当前配置，不能逐变体重新优化：LoveDA 0.5，Potsdam/Vaihingen 0.0，UAVid 0.3，UDD5 0.4，VDD 0.5；DLRSD及当前iSAID-IgnBG配置无背景，预测概率过滤不生效。背景回填阈值为0.0。输入统一Resize到1008×1008，TTA关闭。

## 表格与溯源

五张表与 LoveDA 逐类柱状图均在实验章节引用。两张主表分别采用 RSKT 八域协议（DLRSD，iSAID 十五类）与 SegEarth 八域协议（384 张非 xBD OpenEarthMap，iSAID 十六类），均包含 Full 与唯一的Semantic-only基线。每表 Avg. 为八项 mIoU 的等权平均，缺项为 --；前表包含 DLRSD 源域，不视为纯目标域平均。多种子先计算各 seed 的八域平均，再汇总均值和样本标准差。核心结构表7行，图文组合表4行，共10个不同训练变体；效率表包括 Semantic-only、Semantic+Instance、无类内注意力、无类间注意力和 Full；不改变精度主表的唯一基线。LoveDA 逐类柱状图使用本地两方法的相同评测选择。

正式填数要求实际 eval_id、seed、checkpoint SHA-256、数据划分与协议，且评测完整。文献与本地分区，不混算综合平均；原报告来源不改写。效率统一设备、精度、输入、提示数量、批量、预热、同步和缓存条件，在相同推理条件下实际测量。缺失值为 --，不是0。

## 比较与双协议结果选择

文献引用、两表各自的 iSAID 协议列与紧凑表注的展示统一遵循[comparison_policy.md](comparison_policy.md)，不在此重复维护。主表本地结果的 iSAID 选择键为 iSAID-15-IgnBG 与 iSAID-16-BG；标准结果仍为 eval_dataset=isaid，以不同 eval_protocol_id 区分，复用同一种子／权重。

OpenEarthMap 本地入口为 configs/test/openearthmap.py，protocol ID 为 openearthmap_wo_xbd_val384_native9_resize1008_v1；采用含背景九类主 miou，landcover8 仅为额外分组，不替代主表值。

含背景验证入口已实现：configs/test/isaid_16_bg.py，背景参与前向，prediction_prob_threshold=0.8，background_prob_threshold=0.0；15类入口为isaid_15_ignbg.py，背景忽略。两种协议读取相同原始标签，采用各自固定映射。实际工程与实验任务只维护于[manuscript_status.md](manuscript_status.md)。

## 图示样例来源

Figure 1–3 使用用户上传的五组 Potsdam 无 GT 可视化中的一个主样例及两张输入叠片背景；文件与参数指纹见 figures/assets/potsdam/manifest.json。建筑类 ID 1 对应提示 ID 2；学生／教师的逐类与逐提示 PNG 相同，概率共享 0–1 色标，模板 0–3 共享原始余弦范围。它们仅用于结构图，不作为新的评测分数或其他方法的复现证据。原始实例数据缺失，按用户确认使用矢量示意。

当前导入的 UAVid 为1020张测试图像，VDD为40张测试图像；协议ID分别为uavid_7class_merged_car_test_resize1008_v2与vdd_test_resize1008_v2。消融Avg.固定对LoveDA、Potsdam、Vaihingen、OpenEarthMap四项未舍入mIoU等权平均。

## 五变体性能实测

用户提供五条路径的原始性能汇总，保存在 data/performance/loveda_summary.json，600 次测量、七提示。测试设备由用户确认为 NVIDIA GeForce RTX 4080 系列、自动混合精度；测试期间仅运行性能测试推理进程。具体型号后缀、AMP dtype 与完整逐变体 JSON 未提供，不据 nvidia-smi 的 CUDA 显示推断 PyTorch 运行时版本。已确认字段与缺失项在 provenance.json 登记。

正式延迟使用文本缓存预热后的逐图完整推理，包含 RemoteCLIP 图像编码和 score embedding；两个原始基线不构建 RemoteCLIP。无类内／无类间路径直接移除 Full 的相应模块，weights_source 为 full_ablation，属于计时消融，不与独立训练精度消融混淆。FPS 使用同一汇总中的 fps 字段（与未舍入平均延迟的倒数一致），展示一位小数并对最大值加粗。显存采用峰值 allocated 而非 reserved，单位为十进制 GB；Trainable 按 requires_grad 张量统计。

## 当前定量输入

最新输入为 `../data/evaluations.csv` 的93条完整评测汇总（seed42，含10条semantic_presence供归档），论文仍只展示Semantic-only基线。主表和消融选择器已切换到CSV中的实际eval_id，原83份JSON作为历史证据保留。审计见 `../data/evaluations_audit.json`；CSV仅含汇总指标，不包含最新逐类计数。LoveDA柱状图在完整匹配检查后引用已存历史逐类记录，两个来源eval_id分别登记。

OpenEarthMap当前预测阈值为0.04，主指标保持384图、含背景九类；全部数据集的实际提示数量和阈值已更新到table_spec.json及配置快照。Full两套八域Avg.为67.1和60.1，四域消融Avg.为58.3。

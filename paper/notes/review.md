# 当前论文检查记录

## 主张与证据

| 内容 | 核验依据与边界 |
| --- | --- |
| 主表文献值 | data/literature_results.csv 与 data/comparison_audit_20261124.json；引用来源，不代表本地复现 |
| 两套八域比较与平均分 | comparison_policy.md：RSKT 表含 DLRSD、iSAID 15-IgnBG；SegEarth 表含 OpenEarthMap、iSAID 16-BG；两表均有 Full 与唯一的 Semantic-only 基线，八项齐全才计算等权 Avg.，多种子在 seed 内先平均 |
| OpenEarthMap 文献补录 | 11 个数值逐格匹配已选论文版本及表格，PDF 指纹与既有来源相同；RSGPNet 原文未报告该数据集，保留 --，不拼接第三方复现值；来源及页码见 literature_fill_audit.md |
| 本地权重与结果复用 | data/native_results/paper_final的83份正式记录及import_audit.json；seed42、完整样本数、每变体同一checkpoint、同协议同样本清单，以及逐类IoU与mIoU一致性均已核验。两张主表、逐类图及精度消融复用同一选择器；效率表另用用户提供的五变体实测摘要 |
| 当前模型与配置 | notes/experiment_config_snapshot.json、notes/source_snapshot.json；当前默认值不称实测最优值 |
| 聚合正文与公式 | models/aggregation_attention.py 与 models/feature_aggregation.py：两个完整块、语义仅引导 Q/K、条件特征提供 V、块内共享三尺度普通窗口与三个标量 Softmax 融合 |
| SDF 与推理正文 | models/semantic_detail_fusion.py、models/adapters/semantic_adapter.py 与 engine/evaluator.py：单方向双支路、全配置类别前向、直接类别索引和数据集独立阈值 |
| 当前结构图与真实素材 | figures/assets/potsdam/manifest.json 对应上传包指纹、五组检查记录及选定源文件；Figure 1/2 使用同一主样例与两张 RGB 叠片背景，Figure 2/3 共享四个独立模板图。类建筑与提示 2 的概率 PNG 逐字节一致；教师是冻结原始条件特征分支，概率 0–1、模板共享余弦范围。实例为用户确认的矢量示意，不伪装实测结果；图内连接与模型保持不变 |
| 动机图与引言 | motivation.drawio/PDF 的四个适配位置子图；ROSE 原文 https://arxiv.org/html/2611.28112v1（III-A 至 III-D，含竞争类别保护），ProC 官方说明 https://github.com/YanghuiSong/ProC-SAM3；区分提示构建与响应选择两种离线策略，保留参数冻结／监督适配差异，不声称已有方法没有类别关系 |
| 聚合图机制与视觉 | aggregation.drawio/PDF 为无字母子图的连续单块图；对照 models/remoteclip_guidance.py 保留 64 独立模板向量、相似度图、稠密图像融合与早期分数短接；对照 aggregation_attention.py 区分 Q/K 指导与特征值，FPN 仅到类内 Q/K。引导每次前向生成一次并在块间复用，梯度保留；两个残差只更新特征，图注精简为引导生成、Q/K 与 V 的分工及残差更新，归一化等细节留在方法正文 |
| 聚合图连接器层级 | Figure 3 的真实流程边独立置于顶层 Foreground connectors，底板／节点／文字属于 Artwork；装饰线保留原组。核对源文件父子关系与连接绑定，逐条对照导出 PDF 的箭头端点、跨框路径和交叉处，几何位置与节点文字保持原样 |
| overview 视觉设计 | 用户确认的白底三板块预览：原生梯形编码器、图标、特征叠片与五类真实图片；灰色训练栏；内部卡片与输出图片留有边距，类间特征沿深度分层，Block 2 顶部、右侧及底部轮廓独立可见。图像／文本输入、Q/K 引导、V 来源与代码核对；占位已替换为真实叠片、概率和预测，保留来源记录；同名跨板块端口复用相同张量 |
| 定性对比素材与正文 | figures/assets/qualitative/manifest.json 与 figure_bindings.json：8个指定样本、72张真实输入/GT/预测overlay，逐文件SHA256校验；统一为相同正方形图格，仅改变显示比例、不裁剪、不重新推理或修改掩码。正文只描述比较设置，不声称单图证明mIoU优势 |
| 统一绘图规范 | figures/STYLE_GUIDE.md 集中规定视觉风格与验收；以 7d43658 的 overview 为参考，paper/AGENTS.md 与两级 README 提供入口。动机图、overview 与聚合图已迁移；定性图已替换为八行九列真实样本，来源与哈希见assets/qualitative/manifest.json |
| 表格与排版 | 两张跨栏主比较表各 11 列，分别有 13／15 行；核心消融与图文微调表保持单栏。实验章节末尾保留 FloatBarrier，防止表格进入结论及参考文献；本轮编译与目检结果见 source_snapshot.json |
| Zotero | 两个 bib 数据库不随表格清理改写；正文引用决定参考文献，集合操作见 zotero_sync.md |

## 验收标准

- 事实：区分已有实现、确定的实验设计与实际测量，不编造本地成绩或宣称引用模型已复现。
- 来源：训练资源列与原论文引用保留，转引和第三方复现只在短表注集中注明实际取数来源；不重复展开外部评测差异。
- 数值：所选原报告值保持不变；未知 iSAID 分数在表注按方法名只出现一次，每张表只有一个确定协议的 iSAID 格；原有 217 条文献记录不改写，新增 11 条 OpenEarthMap 记录。
- 文档：comparison_policy.md 保存长期规则，evaluation_protocol.md 保存本地实验协议，manuscript_status.md 只保留真正未完成事项；删除已被取代的日期式问题清单与重复手抄主表。
- 排版：重新生成并编译；目检主表 iSAID 对齐、核心消融与图文微调表单栏、图注和浮动体衔接。仅在实验末尾设置浮动边界，核对全部实验表先于结论及参考文献，同时减少提前换栏换页；实际结果记录于 source_snapshot.json。

## 正文更新自审

- 事实与证据：摘要、引言、相关工作、方法、实验和结论统一到当前实现；不把固定语义引导误写为冻结、不把尺度标量误写为图像动态权重。
- 逻辑：动机图从匹配、响应、提示适配递进到条件特征更新；承认 ROSE 已考虑类别证据。方法从模板分数生成引导，到类间特征更新、多尺度空间增量融合，再到 SDF 与冻结解码器，保持一条条件特征更新路径。
- 数学：解释新增块索引、尺度集合、插值算子、窗口增量与融合标量；保留普通窗口相对位置偏置，删除移位屏蔽及背景索引恢复。
- 表达：方法的机制、流程与段落标题采用中文，公式及符号说明保留英文；22 个编号公式保持原样，不保留双状态更新及独立类内／类间块的旧表述。
- 本轮文字：比较正文说明两套数据集合、各自 iSAID 口径、平均分及共同基线；方法、公式和原有文献成绩保持不变。新增 OpenEarthMap 来源记录，生成器与维护规则同步更新；本轮再替换 Figure 1–3 的真实素材，更新图注与来源记录。
- 完整性：独立 SDF 图及其导出项已删除，模型融合模块与正文公式保留；动机、总体框架和单块引导详图均已重绘并接入正文，原生 draw.io 与矢量 PDF 同步。定性图已下载并校验八个指定样本的72张图，来源清单记录原始baseline状态均为PASS，源图与PDF同步并加入正文；只作为所选样例展示，不据此推断总体性能。两套评测集合与新补入的文献数值均记录在数据规范中；不将整篇论文视作投稿定稿。

架构图和实际实验的剩余工作只在 manuscript_status.md 维护。

## 文件精简

四份draw.io源图已内嵌全部真实图像。移除外部PNG、原始数组、重复状态/配置导出、预览图与编辑器备份；assets仅保留四份来源/绑定/运行JSON。保留图片来源与原始SHA256，定性绑定额外记录内嵌图格ID及PNG哈希。正式PDF和图稿源码保留，导出与论文构建不依赖已删除副本。

## 真实成绩与表格样式

83份完整单种子正式评测记录原样导入，来源SHA256保留。主表和两张精度消融表已填数，LoveDA逐类值已转为分组柱状图；消融末列改为四域Avg.。所有成绩与费用显示一位小数，成绩列最大值/费用列最小值加粗，并列显示最优同时标注。生成器边界检查通过；整篇XeLaTeX编译11页，目检第7页两张主表、第8页消融表及第9页柱状图/效率表无越界，iSAID协议列保持独立。已补入用户提供的五条推理路径性能实测，不填入估算开销；没有多种子方差或本地重跑外部模型成绩。

五维自审：贡献主张不扩展；正文统计口径已改为实际seed42；结果原件与选择器可追溯；性能原始逐图 JSON 与多种子仍未齐备；模型结构与训练设置未改动。

本次表格更新：服务器83份完整正式结果已重新导入并校验。Semantic-only为唯一本地基线，主表末两行固定Full、Baseline。消融改为LoveDA/Potsdam/OpenEarthMap/UDD5，Full四域Avg.为56.8；两套八域主表Avg.分别为66.1与58.4。21项边界检查通过，正文11页，目检第7页主表、第8页消融表、第9页柱状图/效率表及第10页定性图无越界。外部文献成绩保持原报告，性能表另按用户提供的汇总登记。

## 本轮图表主张与证据

- LoveDA 柱状图：七类 IoU 和 mIoU 直接复用 Full／Semantic-only 的正式 native 选择器；零起点，两方法顺序固定，不从显示值重算均值。
- 性能表：五条路径的原始数字逐项保存在 data/performance/loveda_summary.json；Table V 已包含 FPS，直接读取原始汇总、一位小数展示且最大值加粗；用户确认 RTX 4080 系列 GPU、AMP、测试时仅一个推理进程。未推断具体型号后缀、运行时 CUDA 或 AMP dtype。
- Full 的 12.0% 延迟下降只相对项目内 Semantic+Instance 基线、当前七提示设置，不宣称快于外部方法。无类内／类间路径仅用于计时。
- 五维自审：数据来源可追溯；图表和正文使用同一口径；方法和训练结果不改动；统计与环境缺失如实记录；矢量图及整篇编译目检结果记录于 source_snapshot.json。

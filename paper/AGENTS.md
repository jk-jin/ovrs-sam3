# ReCA-SAM3 中文论文工作区

## 写作流程

- 一般正文与章节标题暂用中文；方法公式及其说明直接使用英文；所有表格、表题、表注、图内标注和图题用英文。其余全文英译等待用户另行指令。
- 2026-11-11行文约定：论文只保留精炼的学术论述；进度、实现现状、缺失证据、写作提醒和待办集中记录于 notes/manuscript_status.md。数值缺失保留 --，不能把未完成实验写成已验证结论。
- 主比较拆成两套八域协议：RSKT 集合含 DLRSD，SegEarth 集合以 384 张非 xBD OpenEarthMap 验证图像替换 DLRSD；其余为 iSAID、LoveDA、Potsdam、Vaihingen、UAVid、UDD5、VDD；本方法LoveDA仅七类含背景及逐类IoU；用户明确接受的外部原文报告值可在参考区标注展示，不把未确认口径写成已核实。文献数值保留已登记的论文／出版方表格来源，转引须注明实际取数来源；不以逐仓库复现或拿到付费全文为引用前提，不覆盖Zotero自动导出库。
- 保持 IEEEtran journal 双栏结构，main.tex 通过 input 组织章节；使用 XeLaTeX 和本机中文字体。
- 写架构前先读仓库 AGENTS.md、DESIGN.md，再核对源实现和最终合并配置。源码优先；保留已有正文和用户本地改动。
- 只在用户授权范围内编辑。本轮范围限于 paper/；不修改模型、配置或根目录文档；仅在用户明确要求时提交 Git。
- 当前状态、待实验主张与图计划统一记录于 notes/manuscript_status.md；不累积相互覆盖的历史计划，旧记录通过Git历史查阅。
- 当前实现、最终待确认设计、实验主张分别记录。当前默认值不等于定稿或最优设置，未确认项记入 notes/manuscript_status.md，不在可见正文中插入 TODO。
- 保持Zotero自动导出的references.bib原样；人工核实的新增引用写入references_extra.bib，并核对重复key。
- 不编造结果、尺寸、超参数、文献、协议或基线。待跑或未知表格数值统一写 --，不能当零。核实原始文献后才录入新增引用。
- 引入公式时，在首次出现处解释每个符号、索引、作用轴及必要的尺寸；当前框架未写未核对的推导公式。
- 每节续写前先列提纲，再按段落单一主题写作；更新 notes/review.md 的主张—证据映射和五维自审。
- 架构或结果变更后更新 README 的核对记录、配置快照和实验协议；不能仅靠 commit 识别带本地改动的实现。

## 论文绘图

- 新增或重绘论文图之前，必须阅读 [figures/STYLE_GUIDE.md](figures/STYLE_GUIDE.md)，并核对 [figures/README.md](figures/README.md) 中的当前图示定义与源码／有效配置。
- STYLE_GUIDE.md 是视觉规范的唯一维护位置。后续风格调整更新该文档，不另建重复规范；当前图示和可编辑源文件／PDF／清单保持一致。未完成图任务仍只记入 notes/manuscript_status.md。

## 术语约定

| 用语 | 约定 |
| --- | --- |
| ReCA-SAM3 | RemoteCLIP-Guided Cross-Class Feature Aggregation for Open-Vocabulary Remote Sensing Semantic Segmentation |
| SAM 3 | 首次写 Segment Anything Model 3；全文正文保留 SAM 3 的空格 |
| RemoteCLIP | 面向遥感图像与文本对齐的 CLIP 模型；不推断未经核实的预训练细节 |
| 特征聚合 | RemoteCLIP-guided feature aggregation；固定语义引导参与 Q/K，仅更新条件特征流 |
| 类间注意力 | CrossClassAttention；同一图像同一位置沿展开提示轴交互，包含同类别同义提示 |
| 类内注意力 | WindowSpatialAttention；同一提示内部的空间关系；最终实验设计采用三尺度普通窗口，不设移位窗口消融 |
| 提示条件特征 | `prompt_conditioned_features_72`；完整 SAM 3 编码器及前置提示交叉注意力后的输出，未被聚合模块更新 |
| Semantic–Detail Fusion | 语义—细节融合模块；`SemanticDetailFusion`，单尺度单方向双支路为当前实现 |
| 冻结与适配 | 当前称“对冻结 SAM 3 的遥感适配”；RemoteCLIP 部分微调，整个系统不能称完全冻结 |
| mIoU / IoU | 平均交并比 / 交并比；LoveDA 只使用含 background 的七类 mIoU，逐类 IoU 单独保存 |
| BCE / FFN / FPN / TTA | 首次解释二元交叉熵 / 前馈网络 / 特征金字塔网络 / 测试时增强 |
| 迁移与开放词汇 | 跨数据集不能自动称严格未见类别；需核实训练与目标类别的语义重叠 |

## 编译与审阅

在 paper/ 执行 `latexmk -xelatex -halt-on-error -file-line-error -outdir=build main.tex`。
检查缺字、未定义引用、表格越界和 PDF 双栏布局；build/ 为本地生成目录。
主结果与消融必须记录选择划分和正式评测划分，禁止混用为独立评测证据。


## 比较与文档维护的固定规则

- 图注保留核心机制与必要符号，不逐项说明归一化、激活、梯度和省略步骤；细节在方法正文集中交代。占位图仍需一句标明占位。
- 表注只保留数据来源、必要缩写和缺失值；不恢复来源字母或评测差异长注。核心消融和图文微调表使用单栏；增加主表后表号由 LaTeX 自动更新。实验章节末尾保留一次 FloatBarrier，确保实验表全部先于结论和参考文献；通过提前声明跨栏表减少积压，不在每个小节强制换栏换页。

- 开始修改比较表前先读 `notes/comparison_policy.md`；文献采用原报告值，不因当前外部代码版本、README 或历史预处理绑定再次要求全面复现／联系作者。
- 两张主表的 iSAID 各占一个协议格：RSKT 表十五类忽略 GT 背景，SegEarth 表十六类含背景。未知协议留 --，原值在所属表注按方法名仅列一次；不按训练方式猜协议。两表均含 Full 和唯一的 Semantic-only 基线，Full 始终标为 DLRSD 训练方法。
- 每张表最后一列 Avg. 严格平均八项 mIoU，缺项为 --；多种子先在 seed 内求八域平均，再汇总均值与样本标准差。前表均值包含 DLRSD 源域，不直接比较两张表的平均值。
- UAVid 本地统一七类，文献原值同列展示，不加七／八类或未知协议上标；LoveDA 保留含背景七类。本地映射及评测设置在 evaluation_protocol.md 维护，正文只集中说明一次。
- Full 和唯一的 Semantic-only 基线的 iSAID 双协议使用同一方法／种子的同一权重、不同真实协议 ID；未运行的分数为 --，不能以引用分数代替。
- 方法名引用原论文，转引与第三方复现的实际来源集中写在短表注。ActiveSAM 来源为 ProC-SAM3，GLoP-SAM3 来源为 ROSE-SAM3；GFMR、ConceptBank、PRS-Seg 不恢复比较或正文引用，VLex-SAM3、ConceptSeg 数据继续排除。
- 只保留一份长期比较约定、一份本地评测协议和一份未完成任务清单。已处理事项从状态文档删除，来源证据保留在数据审计中；不要新建重复的日期式清单或手抄第二份数值主表。
- 表格布局必须改生成器与规范后重新生成；检查全部数据行的列数，编译并目检 iSAID 对齐、后续列、未知参考分数与表注。仅编译成功不能声称排版问题已解决。
- Zotero 自动导出库及已有数值不随文档清理改写；删除正文引用不要求从 Zotero 文库删除条目。同步说明仅维护在 `notes/zotero_sync.md`。

# 文献比较与表格约定

本文件维护文献取数、展示和生成规则；本地训练与评测设置见 [evaluation_protocol.md](evaluation_protocol.md)，未完成工作只记录于 [manuscript_status.md](manuscript_status.md)。

## 文献数值与引用

- 文献成绩直接采用选定来源的报告值，保留方法原文与实际取数来源。无需逐仓库复现，也不将外部代码版本、标签处理或其他评估差异作为引用前置任务。
- 方法名后引用原论文；直接取自原论文的数值不另加来源字母。转引或第三方复现按方法分组，在主表短注中引用实际取数论文，不在正文重复展开来源清单。
- SCAN、SAN、SED、CAT-Seg、OVRS、GSNet 使用 RSKT-Seg 的 DLRSD 重评结果；SCLIP、ClearCLIP、ProxyCLIP、CorrCLIP 使用 SegEarth-OV3 报告值。ActiveSAM 使用 ProC-SAM3 复现结果，GLoP-SAM3 使用 ROSE-SAM3 转引值，同时保留方法原文引用。其余方法采用已选原报告。
- 同一行保留选定来源与模型设置，不跨论文逐列挑数；支持 DLRSD 的训练方法采用 DLRSD 设置，SkySense-O 保留 Sky-SA。数值、引用键及来源记录不因精简文字改写。
- 来源版本、表号、页码、指纹及已有评测元数据继续保存在 data/literature_results.csv 和现有审计文件。正文与表注只呈现关键引用，不重复解释外部评测差异。

## 两套协议表

| 项目 | 约定 |
| --- | --- |
| RSKT 协议表 | main_rskt8.tex：DLRSD、iSAID、LoveDA、Potsdam、Vaihingen、UAVid、UDD5、VDD；iSAID 为十五类 IgnBG |
| SegEarth 协议表 | main_segearth8.tex：以 OpenEarthMap 替换 DLRSD，其余七域相同；iSAID 为含背景十六类 BG |
| 表内分组 | Training on remote sensing segmentation data / Training-free；文献组保留训练属性；末尾两行单列ReCA-SAM3与Semantic-only基线，适配数据分别为DLRSD与None |
| 本地方法 | 两张表均包含 ReCA-SAM3、SAM 3 Semantic-only；从同一 main_rows 注册表选择，不复制结果选择器 |
| 平均值 | 每表最后一列 Avg.，严格对八项数据集 mIoU 等权平均、保留一位小数；缺项或 iSAID 口径未归类则为 --，不对剩余项求均值 |
| 多种子平均 | 先为每个种子计算八域平均，再汇总均值与样本标准差；不能平均各域标准差 |
| iSAID | 每张表仅展示对应的一个协议；不同真实协议使用各自 eval_id，不能换算或重复引用同一成绩 |
| 未分类 iSAID | 协议列保留 --，原值按方法名在所属表的一条紧凑参考注中列一次，不按训练属性猜测归类 |
| OpenEarthMap | 本地使用排除 xBD 后的 384 张验证图像，主指标为背景加八类地表覆盖的九类 mIoU；landcover8 分组不替代主指标 |
| UAVid | 文献原值同列展示，不添加 7／8／u 协议上标；本地七类设置在实验说明集中交代 |
| 缺失值 | -- 表示未报告，不估算、换算或填零 |

Full 在两张表、所有数据集与消融中使用同一种子的一份权重；唯一的Semantic-only基线也跨表复用同一原始 SAM3 权重。训练协议 Avg. 包含 DLRSD 源域，不称纯跨域泛化成绩；两表 Avg. 不作直接横向比较。文献平均值从各表实际展示的八个数值重新计算，不照抄可能采用不同子集的原报告均值。现有文献逐域原值保持不变。

OpenEarthMap 数值从各行既定来源的同一版本、同一表补入。RSGPNet 原文 Table II 仅报告四域，因此其 OEM 格仍为 --；不将 ROSE-SAM3 Table I 的另一条复现行 41.9 拼入原文行。新增十一项的 PDF 页码、SHA-256 与逐格来源记录在 literature_results.csv 和当前审计中。

## 生成与排版

1. 修改 data/table_spec.json 与 scripts/build_experiment_tables.py 后重新生成，不能只手改 tables/*.tex。schema_version=3；注册表二十五种方法，RSKT 表十二行、SegEarth 表十五行，每行十一格（方法、训练数据、八域、平均值）。两个本地方法跨两表出现。
2. 表题交代评测协议、指标和单位；表注仅保留必要缩写、平均规则和来源。训练与模型选择在实验设置说明。
3. 两张主对比使用跨栏 table*，LoveDA 逐类对比使用跨栏分组柱状图；核心消融、图文微调和效率表使用单栏 table。新增主表后表号由 LaTeX 自动更新，文档优先用标签或内容名称引用，不缩小整表字号来挤版。
4. 两张宽主表在实验文件开头提前声明；实验章节末尾保留一次 FloatBarrier，确保全部实验表先于结论与参考文献。不在每个小节或每张表后强制清空。保留 flushbottom 和 flushend，编译后检查两套协议表、单栏表、iSAID 对齐及留白。
5. 本地未测成绩和开销保持 --；权重、种子与跨表选择校验保留。实际核验记录在 source_snapshot.json 和 review.md。

## 排除方法与 Zotero

GFMR、ConceptBank、PRS-Seg 不纳入比较或正文引用；VLex-SAM3、ConceptSeg 数据继续排除。references.bib 保持 Zotero 自动导出，references_extra.bib 保存人工补充；本轮不改写两份文献库。删除正文引用不要求删除 Zotero 条目，操作见 [zotero_sync.md](zotero_sync.md)。

## 当前本地填表记录与显示

本地成绩使用data/evaluations.csv的93条最新汇总记录（seed42），data/native_results/paper_final保留83份历史完整评测JSON，源JSON与SHA256清单原样保留，导入与协议/权重/类别IoU复核见data/native_results/import_audit.json。Semantic-only使用原始SAM3 checkpoint，各训练变体在所有域使用同一checkpoint。两张消融表以四域mIoU等权Avg.替代Trainable列。成绩列及 FPS 列最大值加粗，参数量、延迟和显存列最小值加粗；显示到一位小数后并列的值全部保留粗体。原始数值不改写，均值使用舍入前数值。效率数据来自用户提供的五变体实测汇总，不从精度评测日志估算；来源与已确认环境记录在 data/performance/provenance.json。

主表固定以Full作为倒数第二行，Semantic-only (Baseline)作为末行；两行连续展示，不在两者之间插入训练属性组标题。消融固定使用LoveDA、Potsdam、Vaihingen、OpenEarthMap四域；UDD在论文中写作UDD5。

## 开篇雷达图与AdaSeg

雷达图与SegEarth主表共用五方法八域数值，不从图像估读；各轴统一25–80 mIoU（%）截断刻度，圆心为25而非0；不按数据集重新缩放。新加AdaSeg采用arXiv:2611.37175v3第6页Table 1完整一行，第12页附录明确iSAID十六类含背景和UAVid七类合并车辆。AdaSeg在FLAIR上训练配置策略，归入独立的“Frozen segmenter with a trained policy”组；不能归为整个系统免训练。原论文OEM具体图像与背景绑定未完整确立，继续按原报告值参考展示，不宣称严格协议等价。新增8条来源登记，原228条文献记录原样保留；当前总计236条，主表选用175条。

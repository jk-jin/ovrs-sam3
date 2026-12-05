# ReCA-SAM3 论文工作区

正文暂用中文，图表、表题和表注用英文。图注只解释核心机制，表注集中说明数据来源及必要标记；外部评测细节不在论文中展开。表格源数据由 data/table_spec.json 与 scripts/build_experiment_tables.py 管理；本地未测量的成绩与开销为 --。LoveDA 性能数据保留在 data/performance/loveda_summary.json，来源与统计口径见 data/performance/provenance.json。

## 阅读入口

| 文件 | 用途 |
| --- | --- |
| [notes/comparison_policy.md](notes/comparison_policy.md) | 文献直接引用、双协议 iSAID、单列 UAVid、未知值展示与 Zotero 的长期约定 |
| [notes/evaluation_protocol.md](notes/evaluation_protocol.md) | DLRSD 训练、LoveDA 开发域、权重选择、十个消融变体与本地推理规则 |
| [notes/manuscript_status.md](notes/manuscript_status.md) | 只记录未完成的工程、实验、正文和图稿工作 |
| [notes/zotero_sync.md](notes/zotero_sync.md) | 拉取、重新编译、可选集合整理及自动导出 |
| [scripts/README.md](scripts/README.md) | 真实评测选择器、生成命令与证据字段 |
| [notes/review.md](notes/review.md) | 当前主张与证据、验收标准 |

## 实验图表

| 表格 | 内容 |
| --- | --- |
| tables/main_rskt8.tex | RSKT 八域协议：DLRSD＋其余七域，iSAID 十五类；训练方法、Full 和唯一的Semantic-only基线，含 Avg. |
| tables/main_segearth8.tex | SegEarth 八域协议：OpenEarthMap＋其余七域，iSAID 十六类；免训练方法、唯一的Semantic-only基线及 Full，含 Avg. |
| figures/loveda_per_class.tex | 两方法 LoveDA 七类分组柱状图，mIoU 在图注报告 |
| tables/ablation_core.tex | 单栏；Full 与六个单因素变体 |
| tables/ablation_freeze.tex | 单栏；RemoteCLIP 图像／文本微调四组合；共同微调复用 Full |
| tables/efficiency.tex | 五条推理路径的参数量、平均延迟、FPS 与峰值显存；使用用户提供的真实性能汇总 |

```bash
python tools/collect_experiments.py paper/data/native_results/paper_final --output paper/generated/data/results_long.csv
python paper/scripts/test_build_experiment_tables.py
python paper/scripts/build_experiment_tables.py --draft
cd paper
latexmk -xelatex -halt-on-error -file-line-error -outdir=build main.tex
```

正式成绩填写实际标准结果 generated/data/results_long.csv 与选择器，再生成表格。主模型和唯一的Semantic-only基线均在两张表出现；跨表、跨域复用同一种子的一份权重。iSAID 两种协议分别登记真实 eval_id 和 eval_protocol_id。OpenEarthMap 使用 384 张非 xBD 验证图像的九类主指标。Avg. 严格对该表八域等权平均；缺项为 --，多种子先在种子内平均再汇总。协议未知的文献 iSAID 原值只在所属表注保留一次，协议列留 --，不能硬归类。禁止只手改生成 TeX 而不更新数据与生成器。核心消融与图文微调表使用单栏；两张宽主表提前声明，实验章节末尾保留一次浮动边界，防止表格越过结论进入参考文献。栏底对齐与末页平衡由 LaTeX 自动处理。

## 数据与核验索引

- [figures/STYLE_GUIDE.md](figures/STYLE_GUIDE.md)：后续绘图统一规范，包含布局、配色、图标、留白、叠片、Block 层次及验收标准。

- data/literature_results.csv：原报告数值与历史记录；当前 175 项选择（含新增八项 AdaSeg）见 data/comparison_audit_20261124.json。
- notes/literature_fill_audit.md：来源 PDF／补充材料的页码与指纹；不再维护旧的填写清单。
- data/protocol_evidence_20261124.json：已有代码核验记录，不作为逐仓库复现要求。
- notes/experiment_config_snapshot.json：有效配置快照；notes/source_snapshot.json：源码、论文哈希及最新验证结果。
- references.bib 保持 Zotero 自动导出；references_extra.bib 保存人工补充。未引用条目不会进入参考文献。

消融与iSAID双协议入口已实现，运行方式见 ../docs/experiment_suites.md。正文、公式和图注已对齐当前两个完整聚合块、固定语义 Q/K 引导、共享三尺度普通窗口及单方向 SDF。方法的非公式说明暂用中文；公式与符号说明保持英文。overview 是已确认的白底三板块、浅色内部功能组与灰色蒸馏栏视觉基准；五处图像／响应已替换为同一 Potsdam 主样例的真实输出，RGB 使用三图叠片、RemoteCLIP 使用四模板叠片。动机图也使用本项目的实际响应作信息流示意，实例位置按用户确认保留矢量示意；Figure 3 展示相同模板图，张量示意保持不变。素材来源与绑定见 figures/assets/potsdam/manifest.json。动机图已按同一风格更新为代价聚合、响应融合、提示／响应适配及本文特征聚合四子图，纳入 ProC-SAM3 与 ROSE-SAM3；聚合图采用连续单图，重点展示 64 模板相似度与卷积生成 score embedding，以及其在单块内指导类间／类内 Q/K、条件特征提供 V 的关系；三尺度细节保留在 overview；独立 SDF 图已删除。后续新增或重绘统一遵循 [绘图规范](figures/STYLE_GUIDE.md)，文件索引与当前图示定义见 [figures/README.md](figures/README.md)。定性对比图已下载八个目标数据集的指定样本，包含五种外部方法、唯一的Semantic-only基线及Full的真实overlay，并已接入正文；剩余工作见 notes/manuscript_status.md，哈希及检查见 notes/source_snapshot.json。

LoveDA 逐类柱状图由表格生成器从现有正式 native 选择器生成，PDF、数据 JSON 与 LaTeX 图注同步更新；不再生成逐类表。其余五张表保持各自用途，效率表自动编号为 Table V。性能原始值不舍入保存，展示为一位小数。柱状图使用 Matplotlib 矢量 PDF，不依赖 draw.io。

## 最新评测更新

当前表格优先采用 `data/evaluations.csv` 的93条完整seed42记录，选择器和核验见 `data/evaluations_audit.json`。83份历史JSON保持原样；CSV不冒充逐类结果JSON。LoveDA两方法的权重、协议、样本、几何、阈值和三项汇总指标与历史记录一致，逐类图保留实际历史逐类数据及独立来源eval_id。最新Full两套八域Avg.为67.1/60.1，四域消融Avg.为58.3。开篇新增八域雷达图；主表补入AdaSeg v3原报告值，并单列其FLAIR策略训练设置。现有定性图和五变体计时数据保持原样。

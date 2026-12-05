# 当前论文检查记录

## 主张与证据

| 内容 | 依据与边界 |
| --- | --- |
| 最新定量输入 | data/evaluations.csv，93条seed42完整汇总；data/evaluations_audit.json记录输入SHA256、权重、协议、样本和实际选择。CSV报告的服务器JSON哈希尚未按原文件字节验证 |
| 本地结果复用 | 每变体跨数据集固定一份权重；两套iSAID协议独立eval_id。表格和雷达图共用最新显式选择器。Semantic-presence的10条仅归档，精度表仍只保留Semantic-only基线 |
| 逐类证据 | 最新CSV没有逐类IoU。历史83份JSON不改写；仅在权重、协议、类别顺序、样本哈希/数量、几何、阈值、TTA和mIoU/mAcc/pixel accuracy全部一致时引用历史逐类数据。LoveDA图的实际逐类来源eval_id单独登记，不能称新CSV提供了逐类计数 |
| 两套比较 | RSKT含DLRSD源域及iSAID十五类IgnBG；SegEarth含OEM及iSAID十六类BG；Full八域Avg.分别67.1/60.1。LoveDA是开发域，不当作独立泛化证据 |
| 消融 | LoveDA/Potsdam/Vaihingen/OpenEarthMap四域未舍入均值；Full为58.3。核心消融7行，编码器微调4行，两者共10个训练变体 |
| 文献与AdaSeg | 原228条来源记录保留；新增AdaSeg v3八条。第6页Table 1逐格读取，第12页明确iSAID含背景16类和UAVid合并车辆7类。AdaSeg在FLAIR训练策略，单列为冻结分割器/训练策略；不称整个系统免训练。OEM原文设置不等同于已严格绑定本地九类384图 |
| 原论文核对 | ProC原论文arXiv:2606.21863v2第4页Table I与既有SHA256一致；ROSE原论文arXiv:2611.28112v1第7页Table I与既有SHA256一致；SegEarth-OV3原报告行采用42.9/47.4/27.6等既有版本数值，未替换成ROSE中的第三方复现行 |
| 雷达图 | benchmark_radar.json/.pdf/.tex；五方法、八域，共用25–80截断刻度，圆心为25而非0，无逐轴归一化。数值与SegEarth主表选择器一致；原报告方法的监督设置在图注说明。本方法UDD5/VDD低于AdaSeg，正文保留这一边界 |
| 性能 | data/performance/loveda_summary.json与provenance.json保持原样；本轮CSV的RTX4080 SUPER环境仅是精度评测环境，不据此覆盖既有计时环境。Full延迟218.9ms和FPS4.6保持原实测口径 |
| 定性与结构图 | 保留df5d5c2已有图稿、PDF和素材绑定，未重绘结构图或替换定性预测。增加开篇雷达图后，结构图自动变为Figure2–4、LoveDA图为Figure5、定性图为Figure6 |
| 模型范围 | 本轮更新论文和消融验证调度；九个消融默认验证四域，共66项任务。未修改模型结构、训练集、优化器或执行GPU推理。当前代码与方法描述中的旧同义提示差异不在本轮数据更新中重新设计 |
| Zotero | references.bib原样保留；AdaSeg新增引用只写入references_extra.bib |

## 检查与版式

- 23项论文生成器和7项验证调度检查通过；覆盖CSV单位与协议混用拒绝、逐类数据来源、雷达图和表格同源、固定权重、两套iSAID及平均分计算。
- 正式模式重新生成五张表及两张数据图，不以draft掩盖必需结果缺失。
- XeLaTeX编译和页面目检的最终结果记录于source_snapshot.json。主表每数据行11格，核心消融、图文微调和效率表保持单栏；实验末尾保留一次FloatBarrier。
- 第一页雷达图、两张主比较表、单栏消融表及效率表必须逐页目检，不能只凭编译通过认定排版正确。

## 五维自审

- 贡献：不新增未经实验验证的模型贡献；文献比较保留不同监督设置。
- 逻辑：开篇雷达图概览，实验主表给出来源与协议，消融解释结构因素；相同结果复用同一选择。
- 证据：CSV完整性与来源文件哈希可核对；最新逐类计数缺失不补造，历史逐类来源明确；文献表格页码和PDF指纹登记。
- 表达：中文正文、英文图表；成绩一位小数，平均从未舍入值计算；单种子不写标准差。
- 完整性：数值源、生成器、表格、矢量PDF、图注、清单和论文入口同步；未完成事项仅保留在manuscript_status.md。

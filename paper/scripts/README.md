# 论文表格生成与填写

从仓库根目录执行：

```bash
python tools/collect_experiments.py paper/data/native_results/paper_final --output paper/generated/data/results_long.csv
python paper/scripts/test_build_experiment_tables.py
python paper/scripts/build_experiment_tables.py --draft
```

输入为 `paper/data/table_spec.json`（schema_version=3）、文献 CSV 和真实标准结果汇总 `paper/generated/data/results_long.csv`。生成两张独立八域主比较、核心消融、编码器微调、效率共五张表，以及 LoveDA 七类分组柱状图。RSKT 表使用 DLRSD 与 iSAID 十五类；SegEarth 表使用 OpenEarthMap 与 iSAID 十六类。两张表均含 Full 和唯一的 Semantic-only 基线，并各有 Avg. 列。原数据协议表不再生成。已导入服务器 `paper_final` 的83份历史单种子评测JSON及最新93条CSV汇总记录，历史原件保存在 `paper/data/native_results/`，最新汇总与审计为 `paper/data/evaluations.csv` 和 `paper/data/evaluations_audit.json`；效率表读取用户提供的五变体性能汇总，完整原始数值保存在 data/performance/loveda_summary.json；文献选择与来源以comparison_audit_20261124.json为准；历史数值记录保留。

## 选择真实结果

- 主表在每个本地行的 `native_selection` 中按数据集填实际 eval_id、expected_seeds、checkpoint_sha256_by_seed、eval_protocol_id 和 eval_split。
- 核心消融与编码器微调表共用 `ablation_native_selection[variant_id][dataset]`。Full 的选择器必须与主表一致，不允许在不同表格或目标域重新挑权重。
- LoveDA 柱状图直接复用主表的 LoveDA 选择器；七类 IoU 与图注 mIoU 使用同一组种子和 checkpoint。生成 figures/loveda_per_class.pdf、.json 和 .tex，不将舍入后的表格数值作为绘图输入。
- `efficiency_summary` 指向相对 data/table_spec.json 的独立性能汇总，本次为 performance/loveda_summary.json。它不伪装成完整精度评测，不补造 eval_id 或 checkpoint SHA256。provenance.json 记录用户确认的 GPU 系列、AMP、单进程测试和未提供的环境字段。生成器核对变体、提示数、测量次数、参数范围及 FPS/延迟一致性；缺失数据不能自动填零。旧 `efficiency_selection` 仅作为已有标准结果选择器保留。
- 消融两表末列为 `Avg.`：在每个seed内对LoveDA、Potsdam、Vaihingen、OpenEarthMap四项未舍入mIoU等权平均，再汇总seed。
- 本次效率表的 `Trainable (M)` 按用户实际性能脚本的 `requires_grad=True` 参数张量元素数统计，共享参数去重。它包含 RemoteCLIP、聚合、score embedding 和 SDF 中允许求梯度的张量；不等同于梯度屏蔽后真正更新的独立元素数，因而不将含 K 屏蔽的融合 QKV 张量计数解释为有效更新元素数。保留用户汇总中的 102.8M 等原始统计口径，不以估算替换。
- iSAID 本地选择键为 `iSAID-15-IgnBG` 与 `iSAID-16-BG`，每方法／种子同一权重、不同协议 ID；真实结果的 eval_dataset 仍为 isaid。
- OpenEarthMap 本地选择键为 `OpenEarthMap`，eval_dataset 为 openearthmap；选择 384 张非 xBD 验证图像的九类主 miou，不使用 landcover8 分组替代。
- `comparison_tables[].row_ids` 从唯一 `main_rows` 注册表选行；`datasets` 固定每表八域，`isaid_protocol` 选择唯一 iSAID 列。两个本地行共用选择器，Full 始终归为训练方法。
- Avg. 仅在八项协议成绩均有数值时等权计算；缺项不求部分平均。多种子先计算各 seed 的八域平均，再计算均值与样本标准差。
- `dataset_protocols` 是当前配置的人工核对快照，配置改变后须同步核对类别、提示数量与阈值。

所有训练变体及一个仅评测基线的 ID 见 `paper/data/experiment_plan.csv`。十个训练变体及对应模型路径均已实现；实际命令见 docs/experiment_suites.md。计划 CSV 不代表实验已经运行，只有真实标准结果可填数。

不带 `--draft` 时要求全部必需本地成绩、参数测量、效率和协议锁齐全。draft 只为缺失值提供占位，非法数值、身份冲突或协议冲突仍报错。单种子只显示数值，多种子显示均值与样本标准差。直接修改生成的 TeX 可用于排版草稿，但重新生成前应先将正式数值回写结果记录与选择器。

## 文献证据

`evidence_type`区分PDF、出版方HTML表格和出版方摘要。PDF必须有文件指纹、页码、表号；HTML表格必须有出版方URL和表号；摘要只能保留未解决协议，且不能附伪造PDF字段。`method_citekey`和`source_citekey`分别标识方法原文及实际取数来源。

## 排版约束

方法原文引用保留在行名后，实际转引来源在主表短注中分组引用；不生成来源字母、UAVid 协议上标或未解决标签标记。其余表注仅保留必要定义和单位，避免重复实验设置。核心消融和图文微调使用单栏 table，两张主对比保留跨栏 table*，逐类图使用跨栏 figure*。

两张主表每个数据行固定十一格，其中 iSAID 各占一格，最后一格为 Avg.。协议未知或不属于该表时为 --，未归类原报告值按方法名在所属表注仅列一次；数据行不跨列居中。调整后重新生成并目检 PDF，详见[比较规则](../notes/comparison_policy.md)。实际待办见[当前状态](../notes/manuscript_status.md)。

实验章节末尾的 `FloatBarrier` 用于阻止实验表进入结论和参考文献；跨栏主表在实验文件开头提前声明以减轻章末积压。不要将“减少留白”解释为删除全部章节边界。

## 显示精度与最优值

全部数值统一保留一位小数。源CSV和native JSON保留完整原始精度，均值不从已舍入显示值计算。成绩表按列加粗最大值，效率表按列加粗最小值；显示精度下并列最优的值全部加粗。当前只导入seed42，不显示多种子标准差。

重新导入服务器JSON归档并刷新选择器：`python3 paper/scripts/import_server_results.py <archive.tar.gz>`。导入器验证完整记录后替换本地结果快照，按真实协议与权重SHA256登记选择器；不会修改文献报告值。

## 定性样本替换

`update_qualitative_samples.py` 从服务器素材归档替换 Figure 5 的选定数据集行。归档需含 `transfer_manifest.json`，其中 `remote_root`、`selected` 与 `files` 分别记录来源根目录、数据集到样本 ID 的映射、逐文件大小及 SHA256；各样本目录包含原图、GT、七个模型的 overlay 和对应 PASS 状态 JSON。

```bash
python3 paper/scripts/update_qualitative_samples.py /path/to/selected_samples.tar.gz
python3 paper/scripts/export_figures.py
```

替换保留八行九列的现有布局，输入图片按最长边不超过 512 像素嵌入，在原有正方形图格中显示且不裁剪。未选中行保留原始嵌入内容。素材来源与原文件／嵌入文件哈希同步写入 `figures/assets/qualitative/` 的两个清单；不生成新模型预测，也不更新定量实验数据。

## 数据柱状图

生成器使用 Matplotlib 导出矢量 PDF：两方法、七类别、柱顶一位小数、零起点、灰色基线与蓝色 Full。图的 JSON 保存未舍入 IoU、mIoU 和正式选择器。架构图继续使用 draw.io，二者分别维护在 figure_manifest.json 的 figures 与 data_figures 中。

## 聚合评测CSV与雷达图

运行上述collect和build命令时，生成器将 `data/table_spec.json` 的 `evaluation_summary` 指定的93条CSV记录与历史JSON汇总合并，正式表格只使用显式选中的最新eval_id。读取器核对分数单位、完整样本数、同变体权重、跨变体类别/样本/阈值/几何一致性。CSV没有逐类IoU：只在同权重、同协议、同样本、同后处理且mIoU/mAcc/pixel accuracy全部一致时复用历史逐类数据，并单独保存其原eval_id；不由汇总分数构造逐类结果。

同一次build还生成 `figures/benchmark_radar.pdf/.json/.tex`，复用主表的原文数值和最新本地选择器。雷达图五方法、八数据集、统一25–80截断刻度，圆心为25并在图注说明；新增AdaSeg原文v3第6页Table 1、附录第12页标签约定，来源指纹在文献CSV和既有审计中。

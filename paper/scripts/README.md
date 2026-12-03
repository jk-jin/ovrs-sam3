# 论文表格生成与填写

从仓库根目录执行：

```bash
python tools/collect_experiments.py paper/data/native_results/paper_final --output paper/generated/data/results_long.csv
python paper/scripts/test_build_experiment_tables.py
python paper/scripts/build_experiment_tables.py --draft
```

输入为 `paper/data/table_spec.json`（schema_version=3）、文献 CSV 和真实标准结果汇总 `paper/generated/data/results_long.csv`。生成两张独立八域主比较、LoveDA逐类、核心消融、编码器微调和效率共六张表。RSKT 表使用 DLRSD 与 iSAID 十五类；SegEarth 表使用 OpenEarthMap 与 iSAID 十六类。两张表均含 Full 和唯一的 Semantic-only 基线，并各有 Avg. 列。原数据协议表不再生成。已导入服务器 `paper_final` 的83份完整单种子(seed42)正式评测JSON，原件与导入审计保存在 `paper/data/native_results/`；未测量的效率单元格仍为 `--`；文献选择与来源以comparison_audit_20261124.json为准；历史数值记录保留。

## 选择真实结果

- 主表在每个本地行的 `native_selection` 中按数据集填实际 eval_id、expected_seeds、checkpoint_sha256_by_seed、eval_protocol_id 和 eval_split。
- 核心消融与编码器微调表共用 `ablation_native_selection[variant_id][dataset]`。Full 的选择器必须与主表一致，不允许在不同表格或目标域重新挑权重。
- LoveDA 逐类表直接复用主表的 LoveDA 选择器；七类 IoU 与 mIoU 使用同一组种子和 checkpoint。
- `efficiency_selection` 绑定实际标准结果 JSON 中已有的测量。选择器包括 eval_id、checkpoint_sha256、json_path 和 display_scale；不臆造效率 schema，不自动填写零值。
- 消融两表末列为 `Avg.`：在每个seed内对LoveDA、Potsdam、OpenEarthMap、UDD5四项未舍入mIoU等权平均，再汇总seed。
- 效率表的 `Trainable (M)` 填每个变体实际可更新的参数元素数，单位为百万。计入聚合、score embedding、SDF 和未冻结的 RemoteCLIP 参数，排除冻结 SAM 3／教师；共享参数去重。当前 RemoteCLIP attention 微调只更新 Q/V 和位置参数，融合 QKV 张量的 K 部分被梯度屏蔽，统计时应排除该部分，不能简单把整个 `requires_grad=True` 张量都计入。此数值不是模型总参数量或显存占用。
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

方法原文引用保留在行名后，实际转引来源在主表短注中分组引用；不生成来源字母、UAVid 协议上标或未解决标签标记。其余表注仅保留必要定义和单位，避免重复实验设置。核心消融和图文微调使用单栏 table，两张主对比与逐类表保留跨栏 table*。

两张主表每个数据行固定十一格，其中 iSAID 各占一格，最后一格为 Avg.。协议未知或不属于该表时为 --，未归类原报告值按方法名在所属表注仅列一次；数据行不跨列居中。调整后重新生成并目检 PDF，详见[比较规则](../notes/comparison_policy.md)。实际待办见[当前状态](../notes/manuscript_status.md)。

实验章节末尾的 `FloatBarrier` 用于阻止实验表进入结论和参考文献；跨栏主表在实验文件开头提前声明以减轻章末积压。不要将“减少留白”解释为删除全部章节边界。

## 显示精度与最优值

全部数值统一保留一位小数。源CSV和native JSON保留完整原始精度，均值不从已舍入显示值计算。成绩表按列加粗最大值，效率表按列加粗最小值；显示精度下并列最优的值全部加粗。当前只导入seed42，不显示多种子标准差。

重新导入服务器JSON归档并刷新选择器：`python3 paper/scripts/import_server_results.py <archive.tar.gz>`。导入器验证完整记录后替换本地结果快照，按真实协议与权重SHA256登记选择器；不会修改文献报告值。

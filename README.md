# ReCA-SAM3

ReCA-SAM3：RemoteCLIP-guided cross-class feature aggregation for open-vocabulary remote sensing semantic segmentation.

当前实现以 DLRSD 作为训练集、LoveDA 七类验证集，只支持 semantic 模式。SAM3 backbone、encoder、Pixel Decoder 和 semantic head 冻结；RemoteCLIP 图文分支默认做 attention 微调；`core.feature_aggregation` 完整训练。

聚合默认包含 2 个块。每块先在 36×36 上做类间注意力，输出直接加回 encoder feature。再从这份特征生成 36×36、24×24 和 12×12 三个尺度，各做一次 12×12 普通窗口注意力，其中 12×12 尺度覆盖全图。将三路输出对齐到 36×36，用 Softmax 权重加权求和后加回 encoder feature。每层独立学习三个融合 logits，全部初始化为 0，对应初始权重各为 1/3。RemoteCLIP 与 SAM3 使用同一空间朝向的图像，score embedding 通过注意力的查询与键获得梯度。最后在 72×72 做一次语义与细节融合。

## 图片直接生成 overlay

新增无 GT 的图片推理入口 `python tools/visualize.py`，也可用 baseline 的类别 ID 图与 `classes.json` 重绘结果。八数据集共用类别顺序、语义配色、mask alpha=0.4，默认输出原图尺寸；iSAID 的15/16类协议显式区分。使用方法见 [docs/overlay_inference.md](docs/overlay_inference.md)，共享规范见 [configs/visualization/datasets.json](configs/visualization/datasets.json)。

## 环境与权重

依赖见 `requirements.txt`。仓库不包含数据集和预训练权重。默认路径：

* SAM3：`weights/sam3.pt`
* RemoteCLIP：`weights/RemoteCLIP-ViT-L-14.pt`
* BPE：`assets/bpe_simple_vocab_16e6.txt.gz`

机器本地路径可复制 `configs/paths.local.example.py` 为 `configs/paths.local.py` 后覆盖，不要把真实凭据或机器绝对路径提交。

## 五变体性能测试

`tools/benchmark_performance.py` 顺序使用独立进程测试 Semantic-only、Semantic＋Instance、
无类内注意力、无类间注意力及 Full；后三者均保留 RemoteCLIP 和 score embedding。
输出参数量、推理延迟、FPS、峰值显存及逐图测量记录，不读取 GT 或生成 mIoU。

```bash
python tools/benchmark_performance.py \
  --checkpoint work_dirs/reca_sam3_paper/full/seed_42/train/best.pth \
  --dataset loveda --device cuda:0 --precision fp16 \
  --num-images 200 --warmup 30 --repeats 3 \
  --output-dir work_dirs/performance/loveda_seed42
```

默认复用 Full 权重测量两种注意力移除路径，可用 `--no-intra-checkpoint` 和
`--no-inter-checkpoint` 指定独立训练权重；其余参数严格加载。
`--dry-run` 可免 GPU 查看计划，`--only` 可筛选变体。详细边界、路径覆盖和
新 `no_inter` 训练入口见[性能测试指南](docs/performance_benchmark.md)。

## DLRSD 数据准备

将官方 OVRSISBench 的 `DLRSD.zip` 放在 `data/datasets/DLRSD/`，在项目根目录运行：

```bash
python tools/datasets_converters/dlrsd.py data/datasets/DLRSD --overwrite
```

保留压缩包内的官方划分：5601 张训练、1401 张验证；生成 `img_dir/{train,val,all}`、`ann_dir/{train,val,all}`、`splits/*.txt` 和 `processing_metadata.json`。读取 `D2masks`，直接保留 0..16 标签（0 是 airplane），不再减 1，不重新划分。原始 JPEG 字节与压缩包保留。

`--overwrite` 仅替换脚本生成的目录和元数据，用于更新之前的自定义划分；转换失败时原输出保留。`all` 为 7002 张训练与验证样本的并集，不是独立测试集。压缩包也可使用绝对路径，输出目录默认与压缩包所在目录一致；`-o` 可指定输出目录。

## UAVid 测试集数据准备（七类，合并车辆）

将官方带标注的 `test_gt.zip` 放在 `data/datasets/UAVid/`，在项目根目录运行：

```bash
python tools/datasets_converters/uavid.py data/datasets/UAVid --overwrite
```

与 DLRSD 脚本相同，位置参数为压缩包所在目录或 ZIP 路径，输出默认写回该目录（直接传 ZIP 时为其父目录），也可用 `-o/--out_dir` 指定：

```bash
python tools/datasets_converters/uavid.py /path/to/test_gt.zip \
  -o data/datasets/UAVid --overwrite
```

脚本也会在输入目录的 `raw/` 子目录寻找 `test_gt.zip`。直接从 ZIP 读取 `test_gt/seq*/Images/*.png` 和对应的 `Labels/*.png`；允许额外的外层目录或直接以 `seq*/` 开头。不会解压视频，也不需要旧的训练/验证集压缩包、分卷、7z 或 MMSegmentation；仅依赖 NumPy 和 Pillow。

默认按宽 1280、高 1080、重叠 0 裁块，边缘裁块向图像内部对齐，不缩放。图像与标签使用完全相同的裁剪坐标，生成：

- `img_dir/test/*.png`：测试图片裁块。
- `ann_dir/test/*.png`：同名的单通道类别 ID 标注。
- `splits/test.txt`：裁块名称（不含扩展名）。
- `processing_metadata.json`：来源 ZIP、帧数、裁块数、类别映射和裁剪参数。

两种车辆颜色及原始 ID 5、6 均映射为 `car=5`，原始 `human=7` 映射为 6。最终类别顺序为 `background, building, road, tree, low vegetation, car, human`（0..6），忽略像素仍为 255，未知颜色映射为 255。RGB、调色板和原始索引标注均可读取。必须使用官方原始八类标签，不要再次输入已经转换的七类标注。

图片与标注必须按序列和帧名一一对应，重复样本、缺失配对、非测试序列、尺寸不一致或损坏的 PNG 会报错。所有转换完成并验证后才替换输出；`--overwrite` 仅重建上述测试集目录、测试清单和元数据，保留 ZIP、已有 train/val 数据和其他文件。可用 `--workers` 控制并发数，默认最多 4 个；`--patch_width`、`--patch_height`、`--overlap_area` 可调整裁块设置。

`configs/test/uavid.py` 和批量验证现在读取 `img_dir/test`、`ann_dir/test`；评测协议为 `uavid_7class_merged_car_test_resize1008_v2`，与旧验证集成绩区分。官方 150 帧在默认设置下生成 1020 对裁块；以转换日志和元数据的实际数量为准。

## 论文实验与消融

提供 Full 与九个消融配置，统一 DLRSD 训练、LoveDA 七类选权重；两个原始 SAM3 基线仅验证。RemoteCLIP 中间层提取、缓存与配置已删除。完整清单、批量方式及 iSAID 双协议见[实验运行指南](docs/experiment_suites.md)。

```bash
# 只训练严格提示对角消融
python tools/train_experiments.py configs/suites/paper_train.py --only self_only --seed 42 --devices cuda:0
# 在 LoveDA 上加载该消融的指定权重，只验证这一个任务
python tools/validate_experiments.py configs/suites/paper_validate.py \
  --only self_only --seed 42 \
  --checkpoint work_dirs/reca_sam3_paper/self_only/seed_42/train/best.pth \
  --datasets loveda --devices cuda:0
```

训练配置保存在权重旁的 config.json，验证据此恢复消融结构。修改权重选择时可用 --validation-name 创建新的验证目录。

## 训练

```bash
python tools/train.py configs/experiments/main/dlrsd_loveda_full.py
```

查看最终有效配置（包含默认值、CLI 覆盖、seed、路径、阈值）：

```bash
python tools/train.py configs/experiments/main/dlrsd_loveda_full.py --print-config
```

继续训练必须使用原实验目录和原 `config.json`：

```bash
python tools/train.py configs/experiments/main/dlrsd_loveda_full.py \
  --resume-from work_dirs/reca_sam3_paper/full/seed_42/train/latest.pth
```

短调试入口 `configs/experiments/dev/dlrsd_loveda_4k.py` 的验证是截断的（`val_max_iters=500`），只能产生 partial/draft 结果。

验证与推理仅解码学生路径，每个提示块执行一次分割头。原始 SAM3 教师路径仅在训练需要蒸馏监督时执行。

## 独立评测

推荐使用 suite 恢复指定权重的真实结构，避免把消融权重加载到 Full：

```bash
python tools/validate_experiments.py configs/suites/paper_validate.py \
  --only full --seed 42 --datasets loveda \
  --checkpoint work_dirs/reca_sam3_paper/full/seed_42/train/best.pth
```

iSAID 目标为 isaid_15_ignbg 或 isaid_16_bg，分别统计十五类忽略背景和十六类含背景；两者复用同一权重。UAVid 始终为七类。

独立评测写出 `results/<eval_id>.json`，不会重新打开或截断训练 `metrics.jsonl`。原生评测记录需要 checkpoint step；若权重文件没有训练元数据，显式传 `--eval-iter`。

所有数据集都对 `classes` 中的全部类别运行前向，包含配置中的背景类；前向和评测使用相同的类别顺序。`reduce_zero_label` 仍用于原始标签编号转换，例如 LoveDA 原始 1..7 转换为包含 background 的 0..6，原始 0 转换为忽略值 255。

每个 `configs/test/<target>.py` 在 `evaluation` 中独立设置预测概率阈值；例如：

```python
evaluation = dict(
    # 该数据集原有的评测设置
    postprocess=dict(
        prediction_prob_threshold=0.5,
    ),
)
```

分别修改各文件即可使用不同阈值，批量验证同样读取这些设置。合并同义提示后，低于阈值的类别概率置零，等于阈值保留；`None` 关闭。无背景数据集跳过过滤。`evaluation.background_prob_threshold` 独立控制低分位置的背景回填，默认 0.0，使全部类别被过滤为零的位置回填为该数据集的背景 ID。

## 实验记录

每个训练目录包含：

```text
config.json
metrics.jsonl
results/<eval_id>.json
best.pth
latest.pth
iter_XXXXXXX.pth
visualizations/   # 可选
wandb/            # 可选离线文件
```

* W&B 默认离线：`logging.wandb.enabled=True, mode="offline"`；失败只警告并关闭本次 W&B。
* 本地 JSONL 是权威记录，W&B 只记录主要损失、加权贡献、lr 范围、显存、耗时和整体验证指标。
* LoveDA 只使用七类口径（含 background）；`monitor="semantic.miou"`，正式入口完整验证。
* 标准结果格式见 [docs/results_schema.md](docs/results_schema.md)，模板见 [docs/results_template.json](docs/results_template.json)。

## 结果汇总与论文导出

```bash
# 标准结果收集
python tools/collect_experiments.py work_dirs/reca_sam3 \
  --output paper/generated/data/results_long.csv

# 外部 CSV 导入（input-unit 必填；mapping / protocol 显式提供）
python tools/import_results.py --input external/baseline.csv \
  --mapping external/mapping.json --protocol external/protocol.json \
  --input-unit percent --output-dir work_dirs/reca_sam3_paper/imported

# 严格导出论文表格和曲线
python tools/export_paper_results.py --root work_dirs/reca_sam3 \
  --spec paper/export_config.json --output paper/generated

# 只导出表格，不依赖 matplotlib
python tools/export_paper_results.py --root work_dirs/reca_sam3 \
  --spec paper/export_config.json --output paper/generated --tables-only
```

导出器只依赖 Python 标准库；只有曲线导出才导入 matplotlib。正式模式要求完整评测与完整协议元数据；`--allow-incomplete` 只生成明确标记的 draft。

## 配置结构

```text
configs/_base_/model/reca_sam3.py
configs/_base_/loss/semantic.py
configs/_base_/optimizer/reca_sam3_adamw.py
configs/_base_/schedule/
configs/_base_/runtime.py
configs/_base_/logging.py
configs/_base_/visualization.py
configs/datasets/
configs/protocols/dlrsd_loveda_semantic.py
configs/experiments/main/dlrsd_loveda_full.py
configs/experiments/dev/dlrsd_loveda_4k.py
configs/test/
configs/paths.local.example.py
configs/sweeps/
```

64 条 RemoteCLIP 模板集中在 `data/prompt_templates.py`。配置指纹由规范化有效配置生成，排除输出目录、设备、日志、可视化、保存/验证间隔、workers 和数据路径等运行字段。

`configs/_base_/model/reca_sam3.py` 中的 `model.aggregation.share_window_weights_across_scales` 默认为 `True`，同一层三个尺度共用一套窗口注意力参数。设为 `False` 后，每层的三个尺度各自学习一套注意力参数。两种设置下，每层的三个 Softmax 融合参数都独立训练。可用以下命令训练独立窗口注意力。

```bash
python tools/train.py configs/experiments/main/dlrsd_loveda_full.py \
  --cfg-options model.aggregation.share_window_weights_across_scales=False \
  --work-dir work_dirs/reca_sam3_paper/unshared/seed_42/train
```

## 测试

```bash
python -m unittest discover -s tests -v
```

保留当前训练与推理所需的配置、数据增强、优化器调度、提示注意力、特征聚合、语义损失与后处理、消融、93 项验证调度、图片可视化和性能测试。测试在内存或临时目录中使用合成输入，不产生真实实验成绩，也不运行正式权重 GPU 训练。当前论文表格生成器的检查位于 `paper/scripts/test_build_experiment_tables.py`；转换器、旧通用导入导出及日志曲线附加测试已移除。

## 权重与实验目录

模型与配置以当前实现和 [DESIGN.md](DESIGN.md) 为准。加载训练权重时保留对应的 `config.json`，新实验使用新目录；不提供旧参数映射或兼容别名。

# 五变体性能测试

入口为 `tools/benchmark_performance.py`。默认在 LoveDA 验证图像中以 seed 42
固定抽取 200 张图，预热 30 次后测量三轮；每个变体使用独立 CUDA 进程，顺序执行。
图像 batch 为 1，提示分块为 4，SAM 3 输入 1008×1008，RemoteCLIP 输入 504×504。

| 标识 | 路径 |
| --- | --- |
| `semantic_only` | 原始 SAM 3 语义分支，无 RemoteCLIP／聚合／实例 decoder |
| `semantic_instance` | 原始 SAM 3 语义＋完整实例 decoder、匹配分数、实例掩码与融合 |
| `no_intra` | RemoteCLIP＋score embedding＋类间注意力＋SDF＋语义解码 |
| `no_inter` | RemoteCLIP＋score embedding＋类内注意力＋SDF＋语义解码 |
| `full` | 完整 RemoteCLIP 引导流程 |

`no_inter` 不构建／执行类间注意力及其归一化；它不同于仍执行全部投影和注意力的
`self_only`。三个 ReCA 变体均运行 RemoteCLIP 图像编码、64 模板的 score embedding，
其文本编码在首次调用后缓存。Full 默认结构和参数名不变，可加载现有 Full 权重。

双分支基线共享一次图像编码及提示条件编码，每个提示块只运行一次 Pixel Decoder，
同时生成语义与实例掩码。实例置信度为 matching sigmoid 与 presence sigmoid 的乘积，
默认保留不低于 0.5 的实例；实例概率乘该置信度后逐像素取最大值，再与未乘 presence
的语义概率取最大值。融合在 288×288 解码网格上进行，随后走统一类别合并和阈值处理。
这是项目内双分支基线，不冒充 SegEarth-OV3 官方复现。

## 运行

在项目根目录、现有模型环境中执行。准备好原始 `weights/sam3.pt`、
RemoteCLIP 权重、Full 的 `best.pth` 及其同目录的 `config.json`，以及转换后的验证图像。
性能测试不读取标签。

```bash
python tools/benchmark_performance.py \
  --checkpoint work_dirs/reca_sam3_paper/full/seed_42/train/best.pth \
  --dataset loveda --device cuda:0 \
  --precision fp16 --prompt-chunk-size 4 \
  --num-images 200 --warmup 30 --repeats 3 \
  --output-dir work_dirs/performance/loveda_seed42
```

初次可先添加 `--dry-run` 查看五个有效配置；不需要 GPU、torch、数据或权重。
实际测试前的少量图像检查可用 `--num-images 2 --warmup 1 --repeats 1`，另选输出目录。
`--only semantic_only semantic_instance` 或 `--only no_inter` 可只测指定变体。
已有输出目录非空时拒绝覆盖；重新测量使用新的 `--output-dir`。

补充 iSAID 的十五类提示规模测试：

```bash
python tools/benchmark_performance.py \
  --checkpoint work_dirs/reca_sam3_paper/full/seed_42/train/best.pth \
  --dataset isaid_15_ignbg --device cuda:0 \
  --precision fp16 --num-images 200 --warmup 30 --repeats 3 \
  --output-dir work_dirs/performance/isaid15_seed42
```

机器路径可用 `--cfg-options` 覆盖。例如：

```bash
python tools/benchmark_performance.py \
  --checkpoint /data/experiments/full/best.pth \
  --sam3-checkpoint /data/weights/sam3.pt \
  --dataset loveda --output-dir work_dirs/performance/loveda_custom \
  --cfg-options \
  val_dataloader.dataset.img_dir=/data/LoveDA/img_dir/val \
  model.remoteclip.pretrained=/data/weights/RemoteCLIP-ViT-L-14.pt
```

Full 结构优先读取 checkpoint 旁的 `config.json`；如果没有，必须显式提供匹配的
`--config configs/experiments/main/dlrsd_loveda_full.py`。CLI 的设备、精度、提示分块、
关闭 TTA／compile 等统一性能设置优先于配置覆盖。

## 权重与精度实验分开

默认用 Full 权重测 `no_intra/no_inter`，只移除该注意力模块的键，其余权重严格加载。
结果记为 `weights_source=full_ablation`，仅用于计算开销，**不产生 mIoU**。
禁止把直接关模块后的精度当作重新训练的正式消融成绩。

已有独立训练权重时可以指定：

```bash
python tools/benchmark_performance.py \
  --checkpoint work_dirs/reca_sam3_paper/full/seed_42/train/best.pth \
  --no-intra-checkpoint work_dirs/reca_sam3_paper/no_intra/seed_42/train/best.pth \
  --no-inter-checkpoint work_dirs/reca_sam3_paper/no_inter/seed_42/train/best.pth \
  --dataset loveda --output-dir work_dirs/performance/loveda_trained_variants
```

两份消融权重必须与 Full 其余结构一致，严格加载，不自动忽略缺失键。
新增无类间注意力训练入口：

```bash
python tools/train.py configs/experiments/ablation/no_inter.py --device cuda:0
```

它是独立配置，不改变现有十变体训练套件。正式 mIoU 仍使用完整验证集另行评测。

## 测量边界和输出

- 计时从内存中的 RGB 图像开始，包含预处理、CPU→GPU 传输、两路编码、完整提示集合、
  语义／实例相关计算、类别合并、阈值及到统一 1008×1008 GPU 标签图的最近邻缩放。
  不含磁盘图像读取、模型加载、指标计算、可视化、保存和标签图传回 CPU。
- 以 CUDA 同步后的 wall-clock 计时，所有变体使用相同 FP16（默认）、BF16 或 FP32 设置。
  未经实际 GPU 验证不保证不同精度的数值表现；不支持的 BF16 显式报错，不自动换精度。
- 首次前向耗时单独记录 `cold_start_ms`，包含当前提示文本的编码与缓存；不包含模型加载。
  正式延迟统计使用缓存预热后的结果。每轮使用相同图像顺序，三轮总计 600 次预测。
- 峰值显存包含模型权重、文本缓存、输入及中间特征。预热后重置 allocated/reserved 峰值；
  两者分别报告，GB 使用十进制 10^9 字节。参数按实际构建模块计数，包括冻结参数；
  Trainable 按训练冻结设置统计，即使推理全程关闭梯度也不将其改成零。
- 每个变体的 JSON 包含有效配置、提示列表及数量、图片列表、权重 SHA256、软件与 GPU 信息、
  每次延迟及汇总；`.log` 保存工作进程日志。`summary.csv`／`summary.json` 汇总参数量、
  平均／中位／P95 延迟、FPS、峰值显存。`plan.json` 保存完整实验计划。
- 输出为独立性能结果，不混入标准精度结果或自动更新论文成绩。当前不报告 GFLOPs，避免漏统
  自定义注意力与逐提示计算。正式测试请保持 GPU 空闲并固定五个变体的精度和提示分块。

CPU 回归检查：`python -m unittest tests.test_performance_benchmark -v`。
真实 GPU 延迟、显存、正式权重加载和整模型数据测试必须在具有权重、数据的 CUDA 环境执行。

# 图片直接生成 overlay：ReCA-SAM3 与 baseline 统一接口

入口：`tools/visualize.py`。共享显示规范支持 DLRSD、iSAID、LoveDA、Potsdam、Vaihingen、UAVid、UDD5、VDD、OpenEarthMap，数据集参数不区分大小写。服务器统一批量入口 `ovrs_baselines/scripts/run_visualize_eight.sh` 默认排除 DLRSD，在其余八个数据集上生成 Full、Semantic-only 及五种外部模型的对比图。

这是一条无标签推理路径，不经过训练器、评测器或带 GT 的数据集，不需要标注目录，也不生成虚假 GT。模型结构从真实训练配置恢复，训练权重严格加载；旧参数名称或不匹配的消融权重会报错。

## 1. 共用显示规范

唯一规范文件是 [`configs/visualization/datasets.json`](../configs/visualization/datasets.json)。本项目图片推理、baseline 重绘、原有验证可视化都读取其中的语义配色。

- mask alpha 默认 **0.4**：`overlay = round(0.6 * RGB + 0.4 * class_color)`。
- 默认保存**源图尺寸**；模型内部仍按原验证预处理使用1008×1008，模型结构不接受随意改变输入尺寸。
- 可用 `--output-size WIDTH HEIGHT` 指定所有模型相同的显示尺寸。标签使用最近邻恢复尺寸，RGB使用双线性缩放；不对标签做平滑。
- ignore=255 的像素不叠加，保留底图；背景按规范中的黑色叠加，不自动视为ignore。
- 模型/评测的原生类别ID不改变。输出的 `prediction.png` 使用统一显示ID，`prediction_native.png` 保留模型原生ID及尺寸，映射记录在JSON里。不要把显示ID图直接用于原生数据集评测。
- 颜色按语义名和显式别名映射，不能把各模型的第N类直接视为同一类别。未知、歧义类名和未声明的标签ID直接报错。

统一的显示类别顺序从本地现有数据集配置中核对得到：

| 数据集 | 按0起始的显示顺序 |
| --- | --- |
| DLRSD | airplane, bare soil, buildings, cars, chaparral, court, dock, field, grass, mobile home, pavement, sand, sea, ship, tanks, trees, water |
| iSAID | background, ship, store tank, baseball diamond, tennis court, basketball court, ground track field, bridge, large vehicle, small vehicle, helicopter, swimming pool, roundabout, soccer ball field, plane, harbor |
| LoveDA | background, building, road, water, barren, forest, agricultural |
| Potsdam | road/pavement, building, grass, tree, car, clutter |
| Vaihingen | road/pavement, building, grass, tree, car, clutter |
| UAVid | background, building, road, tree, low vegetation, car, human |
| UDD5 | vegetation, building, road, vehicle, background |
| VDD | background, facade, road, vegetation, vehicle, roof/rooftop/building top, water |
| OpenEarthMap | background, bareland, grass, paved surface, road, tree, water, cropland, building |

表中的 `/` 表示同一个类别的同义提示，规范中使用逗号原样记录。别名中包括 UAVid 的 static car/moving car 到现有七类协议 car 的显示合并；该映射只作用于可视化图，不修改baseline原始预测或评测协议。

**iSAID 的两个协议必须区分：**

- `--isaid-protocol 16_bg`（默认）：前向使用现有16类含背景配置，原生ID0..15与显示ID一致。
- `--isaid-protocol 15_ignbg`：前向仍使用现有15类忽略背景配置，原生ID0..14映射到显示ID1..15；没有额外推理背景，也不伪造背景预测。
- baseline 的映射以它自己的 `classes.json` 为准，不依据图像像素值猜测是否需要偏移。

这些是**显示规范**，不是修改训练标签、模型阈值或论文协议。配置中的同义提示通过显式别名映射到同一显示类别，不要求提示字符串与规范名称逐字相同。OpenEarthMap 保留原生 ID 0..8；VDD 使用测试集和 `vdd_test_resize1008_v2` 协议。

## 2. ReCA-SAM3：图片 → overlay

在项目根目录和原推理环境中运行。下面路径是用法示例，需要替换为实际图片和**本项目训练后的checkpoint**；不是声称这些文件已经存在或该权重已在GPU验收。

```bash
python tools/visualize.py \
  --dataset loveda \
  --checkpoint work_dirs/reca_sam3_paper/full/seed_42/train/best.pth \
  --input samples/loveda/example.png \
  --output-dir outputs/overlays/loveda/reca/example
```

默认从checkpoint同目录读取 `config.json`，恢复训练时的真实结构；选择目标数据集后仅切换其推理类别、预处理和已配置的后处理阈值。没有配置快照时必须显式传入匹配结构的 `--config config.py` 或 `--config config.json`，不会默认为Full结构。

需要覆盖机器本地预训练路径时使用已有配置覆盖语法：

```text
--cfg-options model.checkpoint_path=/actual/sam3.pt model.bpe_path=/actual/bpe_simple_vocab_16e6.txt.gz model.remoteclip.pretrained=/actual/RemoteCLIP-ViT-L-14.pt
```

路径覆盖不会放宽训练权重加载。不要把原始 SAM3 checkpoint 当作 ReCA-SAM3 的 `--checkpoint`。

`--input` 支持多个文件或图片目录；目录递归发现常见图片扩展名，按路径排序，同一进程只初始化模型一次。单图直接写入 `--output-dir`；多图使用 `<文件stem>_<路径hash>` 子目录，避免不同目录同名文件相互覆盖，并保存 `inputs.json`。请选择只包含源图的目录，避免把标签或既有输出目录混入输入。

默认使用CUDA，CUDA不可用时直接报错，不悄悄回退CPU。`--device cpu` 可用于明确的CPU调试。原有TTA设置按目标配置执行；这不是全量评测命令。

## 3. Baseline：真实ID预测 → 同规格overlay

baseline仍在各自独立环境中执行自己的真实方法。取得本数据集的原生 `prediction.png` 和对应 `classes.json` 后，用同一入口重绘：

```bash
python tools/visualize.py \
  --dataset loveda \
  --input samples/loveda/example.png \
  --prediction baseline_results/loveda/model_a/example/prediction.png \
  --classes-json baseline_results/loveda/model_a/example/classes.json \
  --output-dir outputs/overlays/loveda/model_a/example
```

此模式不导入Torch或加载模型，只依赖NumPy/Pillow。不传checkpoint；不能输入RGB彩色mask或overlay充当类别ID图。

源 `classes.json` 格式兼容任务中的baseline产物：

```json
{
  "ignore_id": 255,
  "classes": [
    {"id": 9, "name": "building"},
    {"id": 2, "name": "water"}
  ]
}
```

不要求源ID从0连续，也不要求源顺序与本项目一致；图中所有非ignore ID必须有声明。可以声明完整词表，或实际预测所用的类别子集。别名只使用规范中明确列出的映射，无法识别的类应先核实正确语义，再在源声明或规范中补充，不能静默丢弃。

也可在未来服务器脚本中直接导入共享函数：

```python
from utils.overlay import save_overlay

# image: 原始PIL RGB图；labels: 真实模型的二维整数ID数组
# source_classes: 原生类别名列表，或带id/name的列表
save_overlay(image, labels, "loveda", source_classes, output_dir)
```

导出共享JSON：

```bash
python tools/visualize.py --export-spec outputs/overlay_spec.json
```

服务器 baseline 脚本使用本项目的 `utils/overlay.py` 和规范 JSON；这两个文件必须随代码部署。不必往每个模型环境安装 ReCA-SAM3。外部模型必须使用目标数据集对应的类别或 PromptBank，再进入共同渲染层；不能仅修改 `--dataset` 将其他数据集的预测作为目标结果。

## 4. 输出

| 文件 | 含义 |
| --- | --- |
| `overlay.png` | 统一配色、alpha和显示尺寸的结果 |
| `prediction.png` | 统一显示类别ID图，uint8无损PNG |
| `prediction_native.png` | 原生模型ID与原生输出尺寸，保留以便追溯 |
| `color_mask.png` | 统一调色板的彩色图 |
| `original.png` | 未缩放原图 |
| `input.png` | 实际用于叠加的RGB图，和overlay同尺寸 |
| `classes.json` | 显示类别顺序、颜色、别名以及原生到显示ID映射 |
| `visualization.json` | 输入路径、尺寸、alpha、规范SHA256；推理模式还记录协议、权重路径、耗时和显存 |
| `inference_config.json` | 仅ReCA推理模式：本次实际模型/推理配置 |
| `inputs.json` | 实际输入与输出清单 |

默认拒绝非空输出目录；确认覆盖时显式 `--overwrite`。不要使用装有原始图片的目录作为输出目录。

启用训练验证可视化时，原验证接口也使用共同配色，默认 alpha 为 0.4，overlay 优先用 `raw_images_original` 恢复源图显示尺寸。独立验证 suite 关闭图片可视化；无 GT 的任意图片请使用本入口。

## 5. 验证范围

CPU 测试覆盖九个注册数据集的类别映射与现有配置一致、iSAID15/16偏移、源ID置换与别名的逐像素一致性、ignore透明、RGB拒绝、原图/指定显示尺寸、无Torch baseline CLI、无GT batch、严格加载失败以及小型mock模型的完整图片接口。

这些测试不等于真实ReCA-SAM3训练权重的GPU验收；本次未使用真实训练权重执行整模型，也未在服务器生成新批次图片。真实权重、显存及实际图像质量需在下一步服务器运行时核验。

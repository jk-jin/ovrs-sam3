# OpenEarthMap 验证集

本项目新增 `configs/test/openearthmap.py`，使用官方 Zenodo v1 数据包中无需补充 xBD 即可获得的验证 RGB 与配对标签。它是验证集，不加入训练。

## 来源及目录

- 官方包：<https://zenodo.org/records/7223446>，`OpenEarthMap.zip`，9,099,481,727 bytes，官方整包 MD5 `64155d1dc9d3b68536063f79878e1a67`。
- 上游筛选规则：<https://github.com/likyoo/SegEarth-OV/blob/main/tools/dataset_converters/openearthmap.py>。
- 协议说明：<https://github.com/likyoo/SegEarth-OV/blob/main/dataset_prepare.md> 与 <https://github.com/YanghuiSong/ROSE-SAM3/blob/main/data_prepare.md>。
- 类别编码参考上游 `custom_datasets.py` 和 `configs/cls_openearthmap.txt`，以实际配置为准，不仅依据数据集注释。

服务器原始数据路径：

```text
/root/autodl-tmp/ovrs_sam3/data/datasets/OpenEarthMap/raw/
  val.txt                       # 官方验证名单全部500项
  download_manifest.json        # 原ZIP成员名、CRC32、大小、SHA256、缺失RGB名单
  OpenEarthMap_wo_xBD/<地区>/images/*.tif   # 384张验证RGB，保留包内相对路径
  OpenEarthMap_wo_xBD/<地区>/labels/*.tif   # 对应384张标签
```

下载采用官方 ZIP 的 HTTP Range 请求，仅取得这些验证成员及名单，未下载训练/测试成员，也没有补充 xBD。每个成员按 ZIP 中央目录的 CRC32 和大小检查，并记录 SHA256。由于未下载整个9.1GB ZIP，**不宣称验证了整包MD5**。下载程序在服务器任务目录 `ovrs_baselines/scripts/download_openearthmap_val.py`。

## 本次下载实测

已下载并逐对解码检查 **384张RGB + 384张标签**，合计 **1,504,229,766 bytes**；500项验证名单中116项没有包内RGB，已记录。全部图像为RGB，标签为二维uint8，实际出现的标签ID是0..8。每对尺寸一致。

| 原始宽×高 | 图像数 |
|---|---:|
| 1024×1024 | 275 |
| 1000×1000 | 71 |
| 650×650 | 26 |
| 900×900 | 5 |
| 439×406 | 5 |
| 438×406 | 2 |

服务器 `raw/structure_summary.json` 保存上述实测结果；`raw/download_manifest.json` 保存768个成员的逐文件校验信息。尚未生成 `img_dir/val` 或运行评分。

## 同步本地代码后处理

先激活已有项目环境，从项目根目录执行，参数形式与其他数据集转换器相同：

```bash
cd /root/autodl-tmp/ovrs_sam3
python tools/datasets_converters/openearthmap.py \
  data/datasets/OpenEarthMap/raw \
  -o data/datasets/OpenEarthMap
```

也支持将位置参数换为完整官方 ZIP，或指向其解压根目录（含唯一的 `val.txt`）。不需要 mmcv/mmseg；使用项目已有 NumPy、Pillow。默认要求384对；数量不符、标签缺失、重名、标签尺寸或ID不合法时停止。`--expected-count` 仅供明确采用其他数据版本时显式指定，不能用来静默忽略下载缺失。

输出：

```text
data/datasets/OpenEarthMap/
  raw/                          # 原始数据保留
  img_dir/val/*.tif              # 384张原尺寸RGB，文件字节不变
  ann_dir/val/*.tif              # 384张原始二维ID标签，文件字节不变
  splits/val.txt                # 真正可用的384个stem
  processing_metadata.json      # 选中项、缺失名单、尺寸、标签ID、校验值
```

同参数重跑会核对已有文件；不会覆盖内容不同的结果，不删除原始文件。不裁块、不重采样、不生成训练集，不拿缺失RGB对应的标签补齐样本。

## 类别与评分

| 原始ID | 配置类别/同义词 |
|---:|---|
| 0 | background |
| 1 | bareland,barren |
| 2 | grass |
| 3 | pavement |
| 4 | road |
| 5 | tree,forest |
| 6 | water,river |
| 7 | cropland |
| 8 | building,roof,house |

保留0..8，`reduce_zero_label=False`；0为背景，255为忽略值。默认 `semantic.miou` 沿用项目对所有声明类别的计算，额外的 `landcover8` 分组只对ID1..8取类别指标均值；该分组**不把GT背景像素改成ignore**。不能把不同背景协议的分数混报。

新配置沿用项目1008×1008预处理、现有后处理和GT随预处理/预测尺寸对齐的评分路径；它没有照搬baseline各自的448输入或调优阈值。因此相同384张样本不代表完全相同的模型预处理/推理协议。

## 加载Full权重评分

```bash
cd /root/autodl-tmp/ovrs_sam3
python tools/train.py configs/test/openearthmap.py \
  --eval-only \
  --load-model-from work_dirs/reca_sam3_paper/full/seed_42/train/best.pth \
  --work-dir work_dirs/test/openearthmap_full_seed42 \
  --seed 42 --device cuda
```

如需先只检查配置解析（不加载模型），运行 `python tools/train.py configs/test/openearthmap.py --eval-only --print-config`。

使用 `--load-model-from`，不使用训练续跑的 `--resume-from`。输出评分与逐类指标沿用项目现有结果系统。该命令留给用户同步、处理后运行；本次不启动整套评分，也不声称已有mIoU结果。

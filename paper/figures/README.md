# ReCA-SAM3 可编辑论文图

四份原生 draw.io 图稿与同名 PDF 已对齐当前模型；结构、文字和连线保持矢量可编辑，Figure 2–4 嵌入真实 Potsdam 图片。图内文字和图注使用英文；没有独立 SDF 图，总体框架仅保留 SDF 模块。源图由可编辑形状、文字、图标和连接器组成。

后续新绘图和重绘统一遵循 **[论文绘图规范](STYLE_GUIDE.md)**。该文件集中维护布局、色值、字体、留白、特征叠片、Block 层次、图像使用和验收要求；本页维护文件入口与当前模型的图示定义。视觉参考为已修正间距的 overview；motivation 与 aggregation 均已按同一风格重绘，定性模板保留现有图稿。

## 文件与正文接入

| 图 | 可编辑源文件 | 论文图片 | 正文状态 |
| --- | --- | --- | --- |
| 动机 | [motivation.drawio](src/motivation.drawio) | [motivation.pdf](motivation.pdf) | 引言中 Fig. 2，2×2 四种适配位置对比 |
| 总体框架 | [overview.drawio](src/overview.drawio) | [overview.pdf](overview.pdf) | 方法中 Fig. 3，三板块、特征叠片与灰色训练参考栏 |
| 引导生成／单块聚合 | [aggregation.drawio](src/aggregation.drawio) | [aggregation.pdf](aggregation.pdf) | 方法中 Fig. 4，连续单图：64 模板引导生成与单块内 Q/K、V 路径 |
| 定性对比 | [qualitative_comparison.drawio](src/qualitative_comparison.drawio) | [qualitative_comparison.pdf](qualitative_comparison.pdf) | 已接入正文，八个数据集的真实样例 |

## 当前图示定义

- 动机图采用 2×2 白底子图：(a) CAT-Seg／RSKT-Seg 的匹配代价聚合；(b) SegEarth-OV3 的解码响应融合；(c) ProC-SAM3／ROSE-SAM3 的提示与响应适配；(d) ReCA-SAM3 的解码前条件特征聚合。(c) 中两条离线路径是替代策略，ROSE 依据无标签图像冻结响应选提示，不能画成二者串联。
- 动机图用真实 RGB 叠片、建筑概率图、预测与蓝色条件特征叠片区分对象。依用户约定，实际图片来自本项目，仅用于说明信息流，不代表所标方法的复现结果；无标签校准区也只用真实 RGB 叠片作数据示意。压缩包没有实例结果，Instance 位置按用户确认保留原生矢量示意并标明 Schematic，不将语义二值图冒充实例输出。冻结模块用雪花，(b)/(c) 的免训练与 (d) 的监督适配明确区分；SDF 的跳连及空间细节由方法正文说明。各子图按主要适配位置归类，不表示范式互斥，也不声称已有方法未考虑类别证据。
- 总体图分为类别条件特征生成、RemoteCLIP 引导聚合、融合与分割三个板块。主推理流程与训练蒸馏栏分开，视觉表达按 STYLE_GUIDE.md 执行。
- Block 1 与 Block 2 均含类间注意力和多尺度窗口注意力，不同完整块独立参数化，块后执行最终 LayerNorm。类间示意展示同一位置在示例提示间的联系；类内示意展示三个普通窗口尺度及共享参数。语义引导在两个块中复用，仅表示 Q/K 引导，绿色 FPN 引导只用于窗口 Q/K，条件特征提供 V 并接受残差。
- 原始条件特征与 FPN72 接 SDF，高分辨率 FPN 接冻结解码器。同名 ``to (b)/(c)'' 与 ``from (a)'' 端口表示相同 SAM 3 张量的复用，用于避免额外的跨图长线，不表示新增模型支路。输入图像只接图像编码路径，文本提示接 SAM 3 提示条件路径与 RemoteCLIP 文本编码器。
- overview 的五处图片已替换：主 RGB、学生／教师建筑概率和最终预测使用同一 Potsdam 裁块；另两张实际 RGB 只作为输入叠片背景。RemoteCLIP 叠片展示该主样例建筑类别的模板 0–3，不平均；Figure 4 的 64-map 栈也展示相同的四个模板。学生／教师使用共同 0–1 概率色标，模板使用共同余弦相似度范围 0.0499023423–0.1822265685。特征叠片及提示交互图仍为结构示意。
- Figure 4 的 Artwork 图层存放底板、节点与文字；其上方独立的 Foreground connectors 图层存放全部流程连接器，防止嵌套分组遮挡箭头。装饰网格仍留在张量组内；调整布局时通过绕行避开节点文字，并同步检查 PDF 的端点与跨框路径。
- Figure 4 不设分栏或字母子图，只展开一个 aggregation block。块外上方表示每次前向生成一次、由各块复用的引导准备；块内从左到右为类间更新、残差、类内更新、尺度融合与第二次残差。最终 LayerNorm 位于所有块之后。
- 每个类别提示保留 64 个独立模板文本向量，与最终稠密 RemoteCLIP 图像特征计算 64 张相似度图，不先平均模板。图像特征同时直接进入 score embedding 的图像融合节点。卷积部分保留分数投影、图像融合和早期分数特征到最终空间编码的短接；输出为每提示 256 通道、36×36 的引导。图中省略拼接前的逐像素通道 L2 归一化及卷积内部 GroupNorm/GELU，真实结构以 models/remoteclip_guidance.py 为准。
- 紫色引导进入两种注意力各自的 Guidance LN，再与 Feature LN 输出拼接，构造 Q/K。蓝色条件特征另行投影为 V，是唯一值来源；仅条件特征接受两次残差更新。绿色 FPN 指导只进入类内 Q/K；图中不将语义引导画成被注意力更新的状态或冻结无梯度张量。
- 类内路径概括共享的三尺度普通窗口操作，末尾小型 Σ 节点表示对齐后的增量经本块三个学习标量 Softmax 加权求和；不重复 Figure 3 已有的三路尺度展开，也不新增图像动态门控。类内的特征、语义和 FPN 在每尺度调整分辨率后独立归一化，图注只保留多尺度注意力的概括，不逐项解释省略的归一化与对齐操作。
- 图中没有语义状态更新、移位窗口、CLIP 中间层引导或 SDF 方向旋转。

素材来源、图内图片绑定和原始文件 SHA-256 见 [assets/potsdam/manifest.json](assets/potsdam/manifest.json)；主样例为 `029_2_13_1536_3072_2048_3584`。图片已内嵌于 draw.io，外部 PNG 和原始数组副本已清理；assets/ 仅保留来源、哈希与运行元数据。上传包共五组，但没有 GT、原始基线预测或实例文件，不将其当作完整定性对比证据。

定性对比图现已使用用户指定的八个目标数据集样本：iSAID、LoveDA、OpenEarthMap、Potsdam、UAVid、UDD5、Vaihingen、VDD。列为 Input、Ground truth、Pi-Seg、RSKT-Seg、SegEarth-OV、SegEarth-OV3、ROSE-SAM3、SAM 3 Semantic-only、ReCA-SAM3，共72张真实图片（9列）。GT与预测使用服务器原始overlay，所有图格统一为180×180的正方形，非方形源图直接拉伸显示，不裁剪，不增添裁剪框或人工修饰预测。素材与SHA256见 [assets/qualitative/manifest.json](assets/qualitative/manifest.json)，图内绑定见 [assets/qualitative/figure_bindings.json](assets/qualitative/figure_bindings.json)。直接编辑自包含的 draw.io 源图后运行导出器；图已接入实验正文。所选单图不是数据集总体性能证据。

OpenEarthMap、Potsdam、UAVid、Vaihingen 和 VDD 行使用服务器 `visualization_eight_seed42` 中当前选定的原图、GT 和七种模型产物；OpenEarthMap 当前样本为 `038_kagera_17`，VDD 当前样本为 `034_DJI_10529`。其余三行保留既有素材。清单按数据集记录各自的远程来源，原始图片与状态文件均记录 SHA256；嵌入图片另记录自身 SHA256。

重新选样可使用 `paper/scripts/update_qualitative_samples.py` 读取带 `transfer_manifest.json` 的服务器素材归档。脚本校验原文件哈希、PASS 状态、尺寸、配色与透明度，仅替换选中行的嵌入图片和绑定信息，保留图格几何位置及其他行；随后运行导出器同步 PDF。

## 绘图规范与编辑

所有视觉规则及提交前验收表见 [STYLE_GUIDE.md](STYLE_GUIDE.md)。模型语义以本页、源码和有效配置为准；图的风格不能改变信息流含义。可编辑源图、PDF 和清单须同步，实际核对结果记录在 [source_snapshot.json](../notes/source_snapshot.json)。

## 保存源图后生成 PDF

安装 draw.io Desktop，将 drawio 加入 PATH，或用环境变量 DRAWIO 指定可执行文件。论文只使用 PDF，不额外导出 SVG。在 paper/ 中运行：

```bash
latexmk -xelatex -halt-on-error -file-line-error -outdir=build main.tex
```

.latexmkrc 根据 figure_manifest.json 检查源图与 PDF 哈希，内容改变时调用 draw.io 导出，再编译论文；内容未变时直接使用已提交 PDF。源图改变但 draw.io 不可用时停止构建，避免误用旧图；不启动后台监视器。

也可在仓库根目录导出清单内的图：

```bash
python3 paper/scripts/export_figures.py
python3 paper/scripts/export_figures.py --force
```

更新图时同步提交 .drawio、PDF 和清单。定性图已经替换全部占位并加入正文；后续更换样本需同步素材清单、图内绑定及PDF。


## LoveDA 逐类分组柱状图

`loveda_per_class.pdf` 替代原 Table III，在正文中按 Figure 自动编号；两个方法、七个类别，保留柱顶数值，图注报告 mIoU。`loveda_per_class.json` 由同一正式 native 选择器生成，保存完整精度与来源，`.tex` 为图注入口。生成命令为 `python paper/scripts/build_experiment_tables.py --draft`，需要 Matplotlib；该数据图不使用 draw.io，清单项在 `data_figures` 下单独维护。

## 开篇八域雷达图

`benchmark_radar.pdf` 为正文前部的 Figure 1，使用与 SegEarth 主表完全相同的选择器，比较 SegEarth-OV3、ProC-SAM3、ROSE-SAM3、AdaSeg 和 ReCA-SAM3。八轴共用25–80 mIoU（%）截断刻度，圆心为25而非0并在图注说明，iSAID采用十六类含背景口径。本地值来自 `../data/evaluations.csv`，外部值来自登记的原论文表格；AdaSeg 的 FLAIR 策略监督和本方法的 DLRSD 监督均在图注说明。生成脚本为 `../scripts/build_experiment_tables.py`，可编辑数值与选择器保存在 `benchmark_radar.json`；不使用截图描点或逐轴归一化。结构图依次成为 Figure 2–4，LoveDA柱状图为Figure 5，定性图为Figure 6；LaTeX引用保持自动编号。

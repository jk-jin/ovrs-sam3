# 当前未完成工作

实验设计与比较规则分别以[evaluation_protocol.md](evaluation_protocol.md)和[comparison_policy.md](comparison_policy.md)为准；表格源数据为 data/table_spec.json。这里只记录仍需落实的事项，不累积已解决问题。

## 实验运行

- 将服务器上已完成的训练与验证结果登记到标准 native 记录，锁定种子集合与各变体的同一份选定权重，再生成论文表格。仓库尚未登记正式 native 成绩，不能将此等同于服务器尚未完成实验；当前本地结果格保持 --。
- 为 Full、Semantic-only、Semantic × Presence 补齐两套八域协议的结果，尤其是 OpenEarthMap 的 384 张非 xBD 验证图像、九类主 mIoU，以及 iSAID 的十五类忽略背景／十六类含背景结果。共享数据集与协议复用同一记录，均值只在八项齐全后生成。
- 计算开销暂不测量，相关表格保留 --。


外部模型的代码版本、历史预处理运行绑定或付费全文获取不再列为引用前置任务；文献按来源报告，正文仅保留关键引用，历史元数据保存在现有记录中。没有运行的实验不能写成性能结论。

# 第 2 章　全局颜色与局部视觉词袋的早期融合

组 2-2 · [Word 章节](../../report/chapters/02.docx) · [第 1 章对照](../01/) · [交接协议](../../docs/handoff.md)

于智博提供了首次交接的 HSV 特征。卢远卓负责输入核查、统一特征提取、融合实验、结果复核及本章撰写。主实验沿用第 1 章实际使用的全图 HSV 和 BoVW，按训练集拟合、验证集选参、固定配置后测试的顺序执行。

| 数据集 | 验证选定方案 | C | 验证 Macro-F1 | 测试正确数 | 测试准确率 | 测试 Macro-F1 | 相对 BoVW 增益 |
|---|---|---:|---:|---:|---:|---:|---:|
| Food-101 六类 | 分别 L2 归一化，等权拼接 | 0.1 | 0.4842 | 764 / 1,500 | 50.93% | 0.5068 | 9.07 个百分点 |
| Imagenette | 分别 L2 归一化后拼接 | 0.1 | 0.5618 | 2,216 / 3,925 | 56.46% | 0.5575 | 11.69 个百分点 |

两套数据的全部 16 类，早融 F1 均高于各自的两条单特征基线。相对 BoVW，按图像配对自助抽样 10,000 次估计的准确率差 95% 区间分别为 [6.53, 11.73] 和 [10.19, 13.22] 个百分点。该区间只反映固定模型的样本波动。

## 给第 3、6 章的交接

- **杨晓芳**使用第 1 章的 `hsv_scores.npz` 和 `bovw_scores.npz` 做后期融合。早融的分数只用于对比。要比较两种融合，使用同版的单特征输入和固定清单。
- **郑周锐**读取 `artifacts/<dataset>/<split>/early_scores.npz`。这是 1,280 维全图早融主模型的 margin，按 label_id 排列。验证集形状为 672 × 6 和 1,420 × 10，测试集为 1,500 × 6 和 3,925 × 10。每个数据集的 val、test 目录都提供逐图预测、各类分数与行是真值的混淆矩阵。
- **全组**先用 val 选参。参数锁定后再读取 test。分区模型在表 2-9 单列，主模型保持表 2-6 的全图方案。所有特征、分类器和词典按组内约定通过交接包保存。

在仓库根目录使用 Python 3.12。仅恢复分数和复核已发布指标时，无需原图及二进制权重。

```bash
python -m pip install -r results/02/environment.txt
python code/verify_02.py
python code/check_inputs.py --restore val
python code/verify_02.py --restore val
```

锁定配置后，将最后两行的 val 改为 test。恢复脚本写入 artifacts，先检查样本编号、真值、列序与 argmax。已有不同内容时停止，另存可加 `--root runs/02/restored`。

## 复现实验

完整交接包在新目录解压后，使用其 artifacts 中的原始特征。以下命令在仓库根目录运行。重复实验请换一个新目录名，避免覆盖已锁定的配置和权重。

```bash
python code/early_fusion.py select --inputs artifacts --scores runs/02/replay/scores --work runs/02/replay --out runs/02/replay/results
python code/early_fusion.py test --inputs artifacts --scores runs/02/replay/scores --work runs/02/replay --out runs/02/replay/results
python code/verify_02.py --inputs artifacts --models runs/02/replay/models --out runs/02/replay/results
```

如有课程原图，可在 select 前运行 `python code/extract_hsv.py --stage val --root runs/02/rebuilt --reference artifacts`。在 test 前用同一命令改为 `--stage test`。若要用重提的 HSV，给两条训练命令传入 `--inputs runs/02/rebuilt --bovw-root artifacts`，核对全图特征的文件摘要与第 1 章相同。独立重提可能受环境影响，完整交接包保留了本次使用的矩阵。若缺失词袋，见[第 1 章的重建步骤](../01/README.md)。有原图时可用 `python code/plot_early.py --out runs/02/replay/results` 重绘图表。

重核首次交接的差异需要原始 ZIP 和第 1 章模型。给提取命令增加 `--handoff 文件路径`，再执行 `python code/verify_02.py --handoff 文件路径 --baseline-models runs/01/models --out runs/02/replay/results`。提取和校验命令的 `--out` 应指向同一结果目录。

## 对照设计

全图 HSV 有 16 × 8 × 8 个箱。每图分成四块，每块 8 × 8 × 8，按面积占比合并后为 2,048 维。逐图核对分区计数之和与合并相邻色相箱的全图计数一致。首次交接的四份文件格式合格，但 13,969 个训练和验证样本中有 12,987 行与第 1 章不同。重提的六份全图特征与第 1 章逐字节一致，主实验采用这一版本。

每套数据共拟合 26 次。前 15 次为直接拼接、分别 L2 归一化、三种权重与三个 C 的组合。权重为 0.25、0.5、0.75，拼接向量为 [√α·u, √(1−α)·v]，u、v 是归一化后的颜色与词袋。零向量保留为零。最大验证 Macro-F1 优先，同分取较小 C，再按方案顺序。另做 9 次颜色单路对照与 2 次固定主模型参数的融合对照。

分区早融的测试准确率为 52.47% 和 58.39%。Food-101 的分区早融验证 Macro-F1 为 0.4689，低于全图早融的 0.4842。后续比较使用统一的全图方案。

| 记录 | 文件 |
|---|---|
| 特征提取、首次交接与固定分类器核查 | [训练与验证](hsv_val.csv) · [测试](hsv_test.csv) · [矩阵对比](hsv_comparison.csv) · [预测变化](handoff_predictions.csv) |
| 选择与复现 | [52 次拟合](early_search.csv) · [固定参数和摘要](selection.json) · [测试输入](test_inputs.csv) · [环境](environment.txt) |
| 评价 | [验证指标](val_metrics.csv) · [测试指标](test_metrics.csv) · [逐类对比](test_class_comparison.csv) · [特征体积](feature_stats.csv) |
| 逐图分析 | [纠正及退化](test_changes.csv) · [互补性](test_groups.csv) · [配对区间](paired_bootstrap.csv) · [错例](test_examples.csv) · [图表](figures/) |

**封面脚注建议**　于智博提取两套数据的训练和验证全图 HSV，整理特征摘要并完成首次交接。卢远卓复核交接矩阵，重建统一颜色特征，完成第 2 章早期融合、分区对照、验证选参和逐图误差分析，整理实验代码及报告。

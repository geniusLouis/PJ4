# 第 1 章　统一实验与单特征基线

卢远卓 · 组 2-2 · [Word 章节](../../report/chapters/01.docx) · [划分清单](../../data/splits/) · [交接格式](../../docs/handoff.md)

本次从课程原图独立提取全图 HSV 与 SIFT，按 PJ3 的固定划分重训。每套数据只用 train 拟合视觉词典和分类器。按验证集 Macro-F1 在 0.1、1、10 中选择 C，同分取较小值。保留选中的四个模型，测试前不合并 train 和 val。所有分数列均按 label_id 排序。

| 数据集 | 特征 | C | 验证 Macro-F1 | 测试正确数 | 测试准确率 | 测试 Macro-F1 |
|---|---|---:|---:|---:|---:|---:|
| Food-101 六类 | HSV | 1 | 0.3547 | 543 / 1,500 | 36.20% | 0.3552 |
| Food-101 六类 | BoVW | 1 | 0.4126 | 628 / 1,500 | 41.87% | 0.4176 |
| Imagenette | HSV | 10 | 0.3894 | 1,532 / 3,925 | 39.03% | 0.3775 |
| Imagenette | BoVW | 0.1 | 0.4398 | 1,757 / 3,925 | 44.76% | 0.4346 |

两套验证集中分别有 137 张和 275 张图仅 HSV 判对。后续融合可跟踪这些样本，另统计融合后丢失的正确预测。测试集上 BoVW 相对 HSV 的准确率差分别为 5.67 和 5.73 个百分点。以图像为单位配对重采样 10,000 次，95% 百分位区间分别为 [2.27, 9.13] 和 [3.67, 7.77] 个百分点，仅反映固定模型下的测试样本波动。

## 给第 2、3、6 章的输入

以下命令均在仓库根目录执行。使用 Python 3.12 的独立虚拟环境。仅恢复分数或核验已发布的结果时，无需原图、模型或 PyTorch。

```bash
python -m pip install -r results/01/environment.txt
python code/test_chapter01.py -v
python code/check_inputs.py --restore val
```

- **杨晓芳**可直接读取 `artifacts/<dataset>/val/{hsv,bovw}_scores.npz`。键 `scores` 为 float32 决策分数，Food-101 为 672 × 6，Imagenette 为 1,420 × 10。分数未经概率校准。只用验证集选择后融合参数，配置固定后用 `python code/check_inputs.py --restore test` 恢复测试分数。
- **于智博**可使用组内交接包的同版特征做早融合。HSV 为 1,024 维，用 L1 归一化。BoVW 为 256 维，Food-101 用 L1，Imagenette 用 L2。若用自己或第 3 章生成的特征，按下文核对。
- **郑周锐**可直接读取 [验证集](val_metrics.csv) 和 [测试集](test_metrics.csv) 指标。各数据集的 val、test 子目录提供逐图 `*_predictions.csv`、全类别 `*_margins.csv`、行是真值的 `*_confusion.csv`。按数据集和 sample_id 配对。复核文件摘要时使用指标表中的 score_sha256。

程序按固定清单校验编号、标签、列序和预测，遇到已有且内容不同的分数文件会停止。可以加 `--root runs/01/restored` 将恢复结果写入独立目录。

## 用原图复现

先按[原图说明](../../README.md#获取数据任选一种方式)准备 data/raw。重建脚本复用 PJ2 的逐图提取函数，每图最多保留 128 个 SIFT 描述子。各数据集从 train 抽取 100,000 个描述子训练 256 个视觉词，随机种子为 42。重建会写入 runs/01/reference，已有本章完整交接包时跳过第二条命令。重新运行整套实验时，将所有 replay 换成一个新的目录名。

```bash
python code/prepare_protocol.py --out runs/01/replay/results
python code/rebuild_01.py
python code/check_inputs.py --root runs/01/reference --include-test
python code/train_baselines.py select --inputs runs/01/reference --scores runs/01/replay/scores --work runs/01/replay --out runs/01/replay/results
python code/train_baselines.py test --inputs runs/01/reference --scores runs/01/replay/scores --work runs/01/replay --out runs/01/replay/results
python code/verify_01.py --models runs/01/replay/models --out runs/01/replay/results
python code/plot_baselines.py --out runs/01/replay/results
```

select 只读取 train 和 val，保存 LinearSVC 权重、截距、候选结果和模型摘要。test 校验清单、训练与验证特征、模型摘要后才评价。verify_01 用矩阵乘法独立复算全部决策分数，核对已保存的分数及预测，另检查词典训练编号和关键点计数。耗时随硬件而变，环境记录见 [environment.txt](environment.txt) 与 [selection.json](selection.json)。

## 对齐组员另行提取的特征

第 2 章已核对首次 HSV 交接，主实验采用本章同版特征，见[矩阵差异](../02/hsv_comparison.csv)。第 3 章沿用本章的词袋与单路分数，另建词典时单列对照。与 PJ2 记录相比，[原始关键点计数](sift_comparison.csv)有 2,012 张不同，单图相差不超过 4 个。每图截断到 128 个后仍有 9 张计数不同，计数相同也不能证明特征向量相同。

1. 对照 [train 和 val](val_inputs.csv)、[test](test_inputs.csv) 的 SHA-256。文件一致时可直接用对应的基线。若仅打包方式不同，拿到本章完整交接包后可运行 `python code/verify_01.py --compare artifacts`，逐项比较全部 12 个矩阵。
2. 如果矩阵不同，优先同用一套输入。若决定沿用第 2、3 章的文件，按上述流程用新的输出目录重新执行 prepare_protocol、select、test 和 plot_baselines，两个训练命令均指定 `--inputs artifacts`。先用 `python code/check_inputs.py` 检查训练和验证输入，配置锁定后再测。用对应的新分数和单路结果更新融合对照。重建与 SIFT 计数检查仅用于本章独立提取的输入。

## 结果索引

| 要复核的内容 | 记录 |
|---|---|
| 19,394 张图片、类别、划分与像素重叠 | [清单审计](protocol.json) · [逐类计数](class_counts.csv) · [重复对](pixel_overlaps.csv) |
| 特征来源、归一化、空向量和词典摘要 | [Food-101](food101/features.json) · [Imagenette](imagenette/features.json) |
| 12 次拟合与参数选择 | [验证网格](baseline_search.csv) · [选定配置](selection.json) |
| 逐图互补和逐类指标 | [验证配对](val_pairs.csv) · [测试配对](test_pairs.csv) · [验证分项](val_per_class.csv) · [测试分项](test_per_class.csv) |
| 误差分析 | [配对区间](paired_bootstrap.csv) · [剔除单张重复图](overlap_sensitivity.csv) · [验证样例](val_examples.csv) · [三幅图](figures/) |

Food-101 的训练图 waffles/961486 与测试图 waffles/899285 像素相同。主表按课程划分保留两图。仅剔除测试行复算后，两路准确率变化均小于 0.05 个百分点，未用这项分析选参。

**供封面脚注使用**　卢远卓核对了两套数据的固定划分及像素重叠，重建 HSV 和 SIFT 视觉词袋基线，完成线性分类器选参、逐图分数导出与复核，分析两路预测的互补性、准确率差的配对区间及重复样本的影响，撰写第 1 章。

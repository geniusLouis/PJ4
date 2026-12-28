# 组 2-2 数据、模型与交接协议

## 分工依赖

第 1、2 章已合并。第 3 章可从组内包直接读取单路验证分数，第 4、5 章先把原始 logits 交给第 6 章。具体步骤见[首页](../README.md)。

每套数据各跑一次。特征按 train、val、test 分文件，第一批交 train 和 val。决策分数按 val、test 分文件。先走验证流程，配置锁定后再生成测试预测。为防止同时写文件，每人只更新自己输出的文件名和章节。

| 输出人 | 交接文件 | 内容 | 接收人 |
|---|---|---|---|
| 02 于智博 | `hsv.npz` | 首次交接的 1024 维全图 HSV，L1 | 01 核查，主对照沿用 01 的版本 |
| 01 卢远卓 | `hsv.npz`、`bovw.npz` | 统一版本，HSV 1024 维，BoVW 256 维，Food-101 词袋用 L1，Imagenette 用 L2 | 02、03 |
| 03 杨晓芳 | 词袋对照、词典和描述子 | 另建词典时用新文件名，保留输入摘要 | 01 留档 |
| 01 卢远卓 | `hsv_scores.npz`、`bovw_scores.npz` | margin 各类别的决策分数 | 03、06，另给 02 单路指标 |
| 04 张帅宇 | `transfer_l3.npz`、`transfer_l4.npz`、`transfer_logits.npz` | 256、512 维特征和原模型 logits | 05 收 layer4，06 收 logits |
| 05 竺钱成 | `scratch.npz`、`scratch_logits.npz` | 512 维特征和原模型 logits | 06 收 logits |
| 02 卢远卓 | `early_scores.npz` | 全图早融合 margin | 03、06 |
| 03 杨晓芳 | `late_scores.npz` | 后融合综合分数（margin，越高越好） | 06 |
| 04、05 | `multilevel_scores.npz`、`deep_scores.npz` | 多层、双分支分类头输出 logits | 06 |
| 06 郑周锐 | `ensemble_scores.npz` | 深度决策融合后的 probability | 全组 |

## 代码接口

文件路径为 `artifacts/<dataset>/<split>/<文件名>`。dataset 取 food101 或 imagenette，split 取 train、val、test。按各自标签 CSV 的 label_id 排列列，样本标签使用类别字符串。若 LinearSVC.classes_ 与标签表顺序不同，先重排列再导出。按 ID 核对，不能直接按两个数据加载器的遍历位置拼接。

在 code/ 下的实验脚本中调用 [handoff.py](../code/handoff.py)。下面示例给出调用约定，ids、labels、class_names、features 是提取时的真实样本编号、类别名、完整类别顺序和二维数组。

```python
from handoff import save, load, expected

path = "artifacts/food101/val/hsv.npz"
save(path, "food101", "val", ids, labels, class_names, features, "feature")
X = load(path, "food101", "val", "feature")
sample_ids, y, classes = expected("food101", "val")
```

写入时按清单重排，读取时校验。每个 NPZ 包含 dataset、split、kind 三个标量及 sample_id、label、class_names，矩阵键为 X 或 scores。矩阵是有限 float32，分数宽度为 6 或 10。命令行复核示例：

```bash
python code/handoff.py food101 val feature artifacts/food101/val/hsv.npz
python code/handoff.py imagenette val logits artifacts/imagenette/val/transfer_logits.npz
```

每次交接记下生成命令、种子、依赖、配置、形状、文件校验值及模型来源。衍生实验加后缀保存，勿覆盖标准基线。大型产物通过组内文件渠道传递。仓库忽略 artifacts/ 和 runs/，最终交作业须另将特征与运行所需文件放入提交包，不能只用 GitHub 源码 ZIP。

## 保持可比性

1. 只从 train 学习词典、IDF、模型、全局缩放参数。val 选参数，主指标 Macro-F1，平分优先简单模型。温度校准记录使用的数据。不能用 test 搜权重。分数端点单独标为单路。
2. 两条深度分支对同一图片使用相同的确定性变换。参考 [PJ3 数据模块](../previous/pj3/code/dataset.py) 的 build_transform("val")，包括 train 缓存。导出时不随机裁剪、不开 shuffle，使用 eval 和 inference_mode。训练分类头可以打乱训练批次。
3. [权重清单](../data/checkpoints.csv) 有两组同名不同摘要的模型。原训练找 05、04，复现找 03。先比 SHA-256，再核对清单、标签、模型和来源，保留独立目录。若原模型丢失，请参考 [PJ3 训练命令](../previous/pj3/README.md) 重建，传入 PJ4 原图根目录，记录新摘要。同一组单路与融合比较使用同一份分支权重。
4. PJ2 是全训练池重拟合。PJ4 按 PJ3 固定划分重新训练传统模型，单图描述子可复用。Imagenette 的源 val/ 是 test。Food-101 的已知重复像素对保持原划分并单独讨论。注明 ImageNet 预训练与 Imagenette 类别重叠。
5. 逐图 CSV 交付 sample_id,y_true,y_pred，保留类别名和清单顺序。报告 Accuracy、Macro-F1、逐类结果、混淆矩阵和耗时。逐图预测只有类别名，不能用于重建概率。

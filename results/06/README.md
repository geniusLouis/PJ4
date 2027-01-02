# 第 6 章　郑周锐 · 深度决策融合与逐图比较

| 测试集 | 从头分支权重 | 正确数 | Accuracy | Macro-F1 | 相对原迁移头纠正 / 新错 | 准确率差的 95% 区间（百分点） |
|---|---:|---:|---:|---:|---:|---:|
| Food-101 六类 | 0.15 | 1318 / 1500 | 87.87% | 87.89% | 20 / 7 | [0.20, 1.53] |
| Imagenette | 0.10 | 3881 / 3925 | 98.88% | 98.87% | 2 / 0 | [0.00, 0.13] |

相对第 5 章特征融合分别少判对 9 张和多判对 5 张，两组区间均跨零。Imagenette 与 ImageNet 预训练类别重叠，Food-101 保留既有像素重复对。区间只反映测试图抽样波动。

## 复现

Windows，Python 3.12.14，NumPy 2.3.5，Pillow 13.0.0。仓库根目录按 docs/handoff.md 放入 03 的 late_scores、04 的 transfer_logits 和 multilevel_scores、05 的 scratch_logits 和 deep_scores（两套数据各 val、test）。原图按项目首页准备到 data/raw。01、02 使用仓库逐图 CSV，核对 ID 和标签后与 03 汇总交叉检查。无需单路 margin 包。

```sh
python code/start.py 06
python code/ensemble.py history
python code/ensemble.py val
python code/ensemble.py test
python code/compare_all.py
python code/verify_06.py
```

- history.csv 对照 PJ3 复现记录。正式使用 PJ3 原训练两路 ResNet-18。第 4 章 equal_proj、第 5 章 weighted 均用种子 42。
- val 先在 [0.25,5] 步长 0.05 上分别最小化 NLL，再比较原始及温度缩放概率。w 从 0.05 到 0.95，步长 0.05，最大化验证 Macro-F1，同分优先不校准和靠近等权。search.csv 记录全部候选。两个单路端点单列。test 只读取 selection.json。验证集兼作校准和选模，不是独立评估集。
- files.csv 给出 20 个输入和 4 个概率输出的位置、形状及 SHA-256。NPZ 走组内渠道。没有训练新网络。overall.csv 的 head_params 统计分类头，包含偏置，不含骨干、词典和固定权重。seconds 为空表示没有对应计时。01、02、04 来自各章 metrics，05 取 [PR 5](https://github.com/geniusLouis/PJ4/pull/5) 的 weighted 第 42 号种子整批毫秒数转秒。ensemble 仅计缓存 logits 的概率融合，5 组各 20 次取每组平均的中位数。不同设备、计时边界不宜横比。
- per_class.csv 和 confusion.csv 按标签表列序。paired.csv 以决策融合减对照，种子 42 对同图正确性差值有放回抽样 2000 次，单位为比例。cases.csv 与两张图按原迁移头和决策融合的纠正、新错、共同失败三组各取字典序首个 ID，零例不补图。
- 只复核已有文件时直接运行 verify_06.py。重新导出 NPZ 后须重建 files.csv。耗时随机器变化。

## 首页脚注

郑周锐核验历史逐图结果，实现双分支概率融合与温度校准，完成验证选权、统一评测、配对重采样及原图错例分析，撰写第 6 章。

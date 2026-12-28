# 第 3 章　局部视觉词袋与后期融合

杨晓芳，组 2-2。基于 PJ4 仓库 656b339 的固定清单与第 1、2 章分数。章节见 [03.docx](../../report/chapters/03.docx)。

## 实验结论

| 数据集 | 验证图数 | HSV 权重 | 验证 Macro-F1 | 测试正确数 | 测试准确率 | 测试 Macro-F1 | 比词袋多对 | 比早融多对 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Food-101 六类 | 672 | 0.3 | 48.04% | 716/1500 | 47.73% | 47.64% | 88 | −48 |
| Imagenette | 1420 | 0.5 | 55.76% | 2133/3925 | 54.34% | 53.19% | 376 | −83 |

后融在全部 16 类上都超过两条单路的逐类 F1。与早融相比，后融只在章鱼烧、垃圾车两类取得更高 F1。两个单路都错而后融判对的测试图分别有 43 张和 192 张。两路的第一名可以都错，正确类别仍可能因在两边排名都较高而胜出。

## 从逐图分数复现

在 PJ4 仓库根目录使用 Python 3.12。第 3 章单独运行只依赖 NumPy、SciPy、scikit-learn、threadpoolctl、OpenCV、Pillow、Matplotlib。环境与拟合设置见 environment.json 和各数据集的 bovw_config.json。实测 SciPy 1.16.3、Matplotlib 3.11.2。演示用中文图需要系统安装宋体、黑体、微软雅黑、苹方或 Noto Sans CJK SC 之一。

```bash
python -m pip install -r requirements.txt
python code/late_fusion.py select --out runs/03/replay --artifacts runs/03/replay/files
python code/late_fusion.py test --out runs/03/replay --artifacts runs/03/replay/files
python code/verify_03.py --out runs/03/replay --artifacts runs/03/replay/files --write-cases
python code/plot_late.py
```

使用新的输出目录。已有测试记录时 select 会拒绝覆盖。省略 --out 和 --artifacts 时分别使用 results/03 和 artifacts。绘图脚本从本章已发布的测试表生成方法图与准确率图，权重曲线由 select 生成。无原图也能运行后融。脚本从第 1、2 章的 margins.csv 恢复 float32 矩阵，并与原逐图预测逐条核对。已有同名分数时严格检查内容，不会覆盖冲突文件。

- 验证时仅输入第 1 章的 HSV 和 256 词 BoVW 决策分数。第 2 章全图早融只作比较。每图沿类别维度做总体标准化，恒定行变为零。α 是 HSV 的权重，两端核对单路预测，不参与融合选优。
- 排名法取两路平均并列名次之和的负数。所有候选最终得分并列取最小 label_id。按验证 Macro-F1 选优，同分依次优先等权、排名、距 0.5 较近的权重、较小的权重。selection.json 在读取测试分数前生成，记录清单、标签表、单路配置、验证输入与代码摘要。测试不搜索权重。
- 在新目录重建时，6 份原始验证输入的 NPZ 文件摘要与组内包不同。逐项检查 16 份验证及测试 NPZ 的矩阵与元数据均相等，4 份后融分数的文件摘要也完全一致。两次运行的 26 份预测、指标、混淆、选参及案例 CSV 逐字节相同。计时和输入文件摘要单独记录。
- test_agreement.csv 按两路单特征的对错分组。test_paired.csv 以指定参照和后融比较，fixed 表示后融纠正，lost 表示后融退化。混淆矩阵行是真实类，列是预测类。cases.csv 保留报告 6 个案例的编号、相对路径、预测和得分。纠正取两路与早融均错而后融对的首例。退化取章鱼烧或链锯中词袋、早融对而颜色、后融错的首例。共同失败取这两类中四种方法都错且后融分别错为墨西哥卷饼、丁鱥的首例。

## 独立词典对照

在完整仓库中，先合并组内包的 artifacts 和 runs/01/reference，保留两套训练与验证的 bovw.npz、原词典和 features.json。用以下命令从原包开始。若已有解压图像可跳过第一行，并将 --raw-root 改为实际原图目录。本次在 runs/03/images 下按清单解压了两份已通过 SHA-256 核对的原包，全部 19394 张图通过路径检查。

```bash
python code/setup_data.py "<两份课程 tgz 所在目录>"
python code/build_bovw.py --extract --raw-root data/raw --workers 6
python code/build_bovw.py --out runs/03/replay_bovw
```

收到第 3 章描述子包后，将其中 runs/03 和 artifacts 合并到仓库，直接运行最后一行可跳过原图和 SIFT 提取。要保留已有拟合产物，请先在仓库副本复现。词典、模型和带 k 后缀的特征会重新生成。每个 descriptors.npz 的 sample_id 和 split 标记第 i 行所属样本与划分。有效描述子为 descriptors[i, :counts[i]]，其余是填充。original_counts 是截断前关键点数。保存 uint8 前已逐值核验无损，拟合时恢复为 float32。

复用 PJ2 单图函数，固定种子 42，每图上限 128。训练集有效描述子为 489474 和 1016902，各无放回抽取 100000 个。两种 K 共用相同样本，拟合线程限制为 1。视觉词袋和 LinearSVC 只在 train 拟合，验证集比较 C 为 0.1、1、10，平分取更小的 C。bovw_search.csv 的同一词典在不同 C 行共享建词、编码时间，不能重复相加。两套数据各有 1 张训练图无关键点。重建 K=256 与第 1 章中心数组不同，未替换主实验的词典和分数。新增词典只做训练与验证对照，无需以测试表现选择词典。

## 组内交接

- 郑周锐收取两套数据 val、test 下的 late_scores.npz，类型为 margin。样本按固定清单，类别按 label_id。形状依次为 Food-101 的 672×6、1500×6，Imagenette 的 1420×10、3925×10。摘要见 val_exports.csv 和 test_exports.csv。predict_seconds 仅计从两路现成分数到后融矩阵的时间。
- 卢远卓收取两套 runs/03/<dataset>/ 下的描述子与索引、提取配置、两份词典和分类器，以及 artifacts/<dataset>/{train,val}/bovw_k128.npz 和 bovw_k256.npz。保留原始交接包的第 1 章 256 词输入。大文件不进 Git。
- 供总报告首页脚注使用的个人贡献说明如下。

杨晓芳负责局部视觉词袋与后期融合。在两套固定划分上重新提取 SIFT 描述子，对比 128 词和 256 词词典的精度与耗时，实现逐图分数标准化、等权融合、验证集加权融合及排名投票，导出逐图验证与测试分数，完成单特征、早融、后融的逐类比较和纠错、退化分析，撰写第 3 章。

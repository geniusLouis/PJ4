# 第 5 章　双分支深度特征融合

竺钱成，组 2-2。报告见 [05.docx](../../report/chapters/05.docx)。

## 主要结果

两套数据均在验证阶段选中加权拼接。第 6 章使用种子 42 的原始 logits，类别列顺序沿用 data 下标签表。下表是单个种子的交接结果。

| 数据集 | 入选轮 | 验证准确率 / Macro-F1 | 测试准确率 / Macro-F1 | 相对 PJ3 原迁移头纠正 / 新错 |
|---|---:|---:|---:|---:|
| Food-101 | 16 | 85.27% / 85.28% | 88.47% / 88.50% | 71 / 49 |
| Imagenette | 15 | 98.87% / 98.86% | 98.75% / 98.75% | 16 / 19 |

三个种子的测试 Macro-F1 均值及总体标准差分别为 88.48% ± 0.19% 和 98.71% ± 0.04%。固定同一组骨干，仅改变分类头种子。与原迁移头相比，Food-101 净增 22 张正确，Imagenette 净少 3 张。重训的单路头和原头使用不同的训练条件，比较时须标明基线。

## 运行顺序

从仓库根目录运行。先准备课程原图和 PJ3 原训练的两个 *_scratch_best.pt（竺钱成版本），以及 04 交接包的六份 transfer_l4.npz 和四份 transfer_logits.npz。保持 artifacts 目录结构。权重与特征可直接使用组内完整包，复用时可跳到最后一条命令。下方 WEIGHTS 是权重目录，原图默认位于 data/raw，也可用 --raw-root 指向 PJ2 已解包目录。

```bash
python code/start.py 05
python code/export_scratch.py --weights WEIGHTS --device cuda --workers 4
python code/deep_fusion.py select
python code/deep_fusion.py test
python code/verify_05.py
```

- 导出阶段校验原模型 SHA-256、标签和冻结状态，统一使用 PJ3 验证变换。通过 handoff 按 ID 重排并核对清单。FP32 导出与 PJ3 的 BF16 验证可能有微小差异。实测使用现有 GPU 环境 Python 3.9.25、torch 2.8.0+cu128、torchvision 0.23.0+cu128、NumPy 1.23.5。全组入口 start.py 使用 Python 3.12。其他环境可按仓库依赖安装，CPU 导出可用 --device cpu。
- 训练阶段每路按行 L2 归一化。两种单路线性头和四种融合头使用种子 42、43、44，CPU 4 线程，批量 128，20 轮，AdamW 学习率 0.003、权重衰减 0.01、余弦退火、Dropout 0.2。每种结构按验证 Macro-F1 选轮，同分取最早轮。比较单路及三种初始融合后，在查看测试表现前追加 [0.2a,b] 拼接，a 为从头分支，b 为迁移分支。按融合候选三种子验证均值锁定结构，同分优先参数少者。种子 42 预先指定为交接种子。
- export.json 记录来源与缓存摘要。每套数据的 selection.json 保存配置和 18 份头权重摘要。val、test 下 metrics.csv 为逐次指标，summary.csv 为三种子均值与总体标准差。耗时单位分别为训练秒数（含逐轮验证）及缓存整批前向毫秒数。classes.csv、各预测与混淆矩阵、paired.csv 及 changed.csv 使用种子 42。gates.csv 统计每张图的 256 维门控均值在样本间的分布。
- runs/05 下保存各次模型、日志和门控均值。第 6 章所需 artifacts/{dataset}/{val,test}/scratch_logits.npz 与 deep_scores.npz 均为未经 softmax 的 logits。完整交接包另含三个划分的 scratch.npz、04 的输入缓存、原训练权重和运行脚本。完整包解压到仓库根目录后，原模型目录为 runs/05/source。
- 分支重训使用固定裁剪，原头沿用 PJ3 权重。Imagenette 与 ImageNet 预训练类别重合，未核查样本级重合。保留官方划分中 Food-101 已知跨集合重复像素对。未收到具体课堂反馈原文，章节依据实际基线和实验记录分析改进。

## 首页贡献脚注建议

竺钱成核验从头训练模型并导出两套数据的特征和原始分数，完成双路对齐、六种分类头的三种子消融与验证选模，分析门控分布和逐图纠错得失，交付融合权重及分数并撰写第 5 章。

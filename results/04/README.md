# 第 4 章　迁移模型与多层深度融合

张帅宇，组 2-2。基于 PJ4 固定划分清单与 PJ3 第 3、4 章原训练迁移权重（ResNet-18，IMAGENET1K_V1 预训练冻结骨干）。章节报告见 [04.docx](../../report/chapters/04.docx)。

## 实验结论

| 数据集 | 锁定主方案 | 验证 Macro-F1 (3种子) | 原迁移头测试 Acc / F1 | 主多层融合测试 Acc / F1 (Seed=42) | 主多层融合测试 F1 (3种子均值±标准差) | 相对原迁移头净增正确数 |
|---|---|---:|---:|---:|---:|---:|
| Food-101 六类 | `equal_proj` | 87.85% ± 0.21% | 87.00% / 87.01% | 89.53% / 89.59% | 90.44% ± 0.64% | +38（1,343 / 1,500） |
| Imagenette 十类 | `equal_proj` | 99.00% ± 0.00% | 98.83% / 98.82% | 98.55% / 98.54% | 98.62% ± 0.05% | -11（3,868 / 3,925） |

核心发现：
1. **剥离重训分类头与多层融合的各自收益**：在 Food-101 上，基于确定性缓存特征仅重训 `layer4` 线性头（`l4_linear`，3,078 参数）测试 Macro-F1 为 86.68% ± 0.05%，与原 PJ3 迁移头（87.01%）相近；而在完全相同的线性分类头族内，将 `layer3`（256 维）与 `layer4`（512 维）拼接为 768 维（`concat_linear`，4,614 参数）后，测试 Macro-F1 跃升至 89.38% ± 0.12%（相对 `l4_linear` 净增 +2.70 个百分点），证明多层特征互补确实带来了实质性收益。
2. **双路投影与可学习门控的行为差异**：在 Food-101 上，`concat_mlp`（90.16%）、`equal_proj`（90.44%）与 `gated_proj`（91.12%）进一步超越线性拼接；遵循零测试泄漏原则，两套数据均按固定验证集 3 种子平均 Macro-F1 最高者锁定 `equal_proj` 作为主方案。门控统计表明，Food-101 上 `gated_proj` 赋予中层 `layer3` 约 33.6%–40.8% 的权重（均值 36.8%），而 Imagenette 上仅赋予 12.3%–16.5%（均值 14.7%），超过 85% 依赖 `layer4`。
3. **ImageNet 预训练类别重叠的边界效应**：Imagenette 全部 10 类均为 ImageNet-1K 子集，`layer4` 单层已近乎线性可分（98.83%，仅错 46 张），引入中层 `layer3`（单层 92.80%）难以再带来稳定增益；同时，冻结特征缓存使用确定性中心裁剪，缺少原训练时的随机裁剪与水平翻转正则化，导致近饱和任务上的重训头略低于原迁移头。

## 复现命令

在仓库根目录使用 Python 3.12（需安装 `requirements.txt` 中的 PyTorch、torchvision、NumPy、Pillow、Matplotlib）运行：

```bash
# 1. 核对固定划分与原图、PJ3 迁移权重摘要
python code/check_project.py --raw-root data/raw --weights "<PJ3_weights_dir>"

# 2. 导出冻结 ResNet-18 的 layer3 (256维)、layer4 (512维) 与原迁移头 logits
python code/export_transfer.py --raw-root data/raw --weights "<PJ3_weights_dir>" --batch-size 64 --workers 4 --threads 8

# 3. 验证集网格搜索 + 3 随机种子消融 + 锁定主方案并导出 val/multilevel_scores.npz
python code/multilevel_fusion.py select --threads 8

# 4. 读取锁定配置与保存的融合头权重，在固定测试集上一次性评价并导出 test/multilevel_scores.npz
python code/multilevel_fusion.py test --threads 8

# 5. 独立复核全部 NPZ 形状/SHA-256、BatchNorm 冻结审计、指标、混淆矩阵并提取典型错例
python code/verify_04.py --write-cases

# 6. 生成第 4 章全部 5 张图表
python code/plot_multilevel.py --raw-root data/raw
```

## 冻结与数据一致性核查

- **权重来源**：使用 PJ3 第 3、4 章原训练迁移权重：
  - `food101_transfer_best.pt`：`4f913891340d382c90fa2b9b43aa7e79bfd263e78d81f40dfd89e9786433e65e`（第 9 轮，原记录 val Macro-F1 = 0.822969）
  - `imagenette_transfer_best.pt`：`d77e7a4481584f9d58cefc6578966bf7577abf5176265cde55d3174c47d6515b`（第 7 轮，原记录 val Macro-F1 = 0.988511）
- **确定性预处理**：train、val、test 三个划分均统一使用 PJ3 `build_transform("val")`（Resize 256 双线性抗锯齿 + CenterCrop 224 + ImageNet 均值方差归一化），关闭随机增强与 shuffle，开启 `eval()` 与 `torch.inference_mode()`。
- **BatchNorm 审计**：导出前后逐张量核对 ResNet-18 骨干全部 60 个参数张量与 20 层 `BatchNorm2d` 的 60 个缓冲区，变化数均为 0；显式逐层前向得到的 `layer4` 与 `logits` 和 `model.backbone(images)`、`model(images)` 最大绝对误差均为 `0.0`。

## 组内交接清单

大文件保存在 `artifacts/<dataset>/<split>/` 与 `runs/04/`（不提交至 Git），并已打包至本地 `handoff/` 供组内传输：

1. **交付给 05 竺钱成**（`handoff/PJ4-04-for-05-transfer-l4.zip`）：
   - 两套数据集 `train`、`val`、`test` 的 `transfer_l4.npz`（`kind="feature"`，形状为 `N × 512`，float32，完整 SHA-256 见 `export_files.csv`）。
2. **交付给 06 郑周锐**（`handoff/PJ4-04-for-06-scores.zip`）：
   - 两套数据集 `val`、`test` 的 `transfer_logits.npz`（`kind="logits"`，原迁移头输出，Food-101 为 `672×6` / `1500×6`，Imagenette 为 `1420×10` / `3925×10`）。
   - 两套数据集 `val`、`test` 的 `multilevel_scores.npz`（`kind="logits"`，锁定主方案 `equal_proj` Seed=42 输出，SHA-256 见 `val_exports.csv` 与 `test_exports.csv`）。
3. **本章节留档**：`artifacts/<dataset>/{train,val,test}/transfer_l3.npz`（`N × 256`）及 `runs/04/<dataset>/multilevel_best.pt` 等融合头权重。

## 供总报告首页脚注使用的个人贡献说明

张帅宇负责迁移模型特征导出与多层深度融合。核验 PJ3 原训练迁移 ResNet-18 权重与 BatchNorm 冻结状态，统一确定性预处理并导出两套数据的 layer3（256 维）、layer4（512 维）池化特征及原分类头 logits 交付下游；在同预算与三随机种子下系统比较原迁移头、单层重训头、768 维拼接线性/MLP 头、等权投影与可学习门控投影融合，剥离重训分类头与多层互补收益，分析门控权重分布、典型错例及 ImageNet 预训练类别重叠影响，撰写第 4 章。

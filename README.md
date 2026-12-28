# PJ4 图像分类与特征融合

复旦大学智能信息处理 · 组 **2-2** · 2027 年 1 月 7 日 23:59 前由一位同学上传 Elearning

**每人都要跑完自己的实验，写好对应的 Word 章节，并把代码、实测结果和报告一起提交到 GitHub。** 组内交接特征和分数后，继续完成自己的实验、分析和报告。第 1、2 章已合并，第 3–6 章可以并行开展。

[六人实验计划](docs/plan.md) · [文件交接协议](docs/handoff.md) · [原图与指导包](https://github.com/geniusLouis/PJ4/releases/tag/course-data) · [课程资料](references/README.md) · [报告规范](report/README.md) · [封面原件](report/cover-template.docx)

## 现在从哪里开始

| 章节与负责人 | 现在做什么 | 下一次交接 |
|---|---|---|
| [01 卢远卓](docs/tasks/01.md) | 已完成统一划分、单特征基线和逐图评价。[报告](report/chapters/01.docx) · [结果](results/01/) | 向全组提供固定特征、单路分数和复现说明，收齐各章后合并总报告 |
| [02 于智博](docs/tasks/02.md) | 已交全图 HSV，卢远卓接手早融实验及报告。[报告](report/chapters/02.docx) · [结果](results/02/) | 于智博复核第 2 章的输入说明和结果，早融分数已在交接包中 |
| [03 杨晓芳](docs/tasks/03.md) | 直接读交接包的两路验证分数做后融，同时完成 SIFT 词典对照 | 将 `late_scores.npz` 给郑周锐，词典、描述子和特征交卢远卓留档 |
| [04 张帅宇](docs/tasks/04.md) | 用 PJ3 迁移权重导出特征，先交最后一层，再做多层融合 | `transfer_l4.npz` 给竺钱成，`transfer_logits.npz` 和 `multilevel_scores.npz` 给郑周锐 |
| [05 竺钱成](docs/tasks/05.md) | 先导出从头训练分支，收到张帅宇的 layer4 后做双分支融合 | `scratch_logits.npz` 和 `deep_scores.npz` 给郑周锐 |
| [06 郑周锐](docs/tasks/06.md) | 先用历史预测验证评测程序，收到 04、05 的原始 logits 后做概率融合 | 收齐各路结果，交 `ensemble_scores.npz`、总表、配对分析和错例图 |

**交接顺序**　03 可直接开工。04 和 05 同时导出，04 先给 05 特征，两人先给 06 原始 logits。06 做概率融合时只需这两份原始分数，等 03、04、05 的融合结果齐了再做总对比。每次交接都要覆盖 Food-101 和 Imagenette。

| 时间 | 组内交付 |
|---|---|
| 12 月 28 日起 | 04、05 优先交训练与验证特征、验证 logits。03 用现成分数跑后融，06 核对历史结果 |
| 12 月 31 日 | 03 交后融验证结果。04、05、06 继续深度融合对照 |
| 1 月 2 日前 | 各章完成验证和消融，锁定参数、权重及随机种子，写好方法和验证部分 |
| 1 月 3–4 日 | 按原清单统一测试，交测试分数和逐图表，补全 Word。**各章提交代码、结果、报告的 PR** |
| 1 月 5–6 日 | 复现核查、合并总报告、核对封面脚注、汇报演练和打包 |
| 1 月 7 日 23:59 前 | 一位同学上传总报告、三次作业代码及所用特征 |

## 运行起点

使用 Python 3.12。在仓库根目录运行命令。第一次下载用 `git clone`，已有副本先保存自己的修改，再切到 main 执行 `git pull --ff-only origin main`。以下以第 3 章为例，其他同学替换编号和分支名。启动检查只读清单，提示缺失的输入文件，不会训练。

```bash
git clone https://github.com/geniusLouis/PJ4.git
cd PJ4
git switch -c pj4/03-late-fusion
python -m pip install -r requirements.txt
python code/start.py 03
```

使用独立虚拟环境。macOS 可用 python3.12，Windows 可用 py -3.12。建议分支名为 `pj4/03-late-fusion`、`pj4/04-multilevel`、`pj4/05-deep-fusion`、`pj4/06-ensemble`。

### 使用群里的交接包

1. 将 `PJ4-2-2-组内协作与实验交接.zip` 解压到独立目录，先看 `先读我.txt`。把包内 `artifacts/` 合并到仓库根目录的同名文件夹，保留已有的个人输出。若同名文件不同，先核对 SHA-256。包内提供训练与验证特征、验证分数和词典。
2. 03 另取 `runs/01/reference/<dataset>/dictionary.npz` 和同目录的 `features.json`，用于核对词典版本。04、05 使用各自的 PJ3 权重和课程原图。06 可先用仓库里的历史结果开发评测。
3. 在根目录运行以下命令，核对两套数据的特征与三路验证分数。没有交接包时，后两条命令也能从仓库的逐图 CSV 恢复分数。参数锁定后将这两条命令的 `val` 改成 `test`，恢复测试分数。需要测试特征时向卢远卓取测试补充包。

```bash
python code/check_inputs.py
python code/check_inputs.py --restore val
python code/verify_02.py --restore val
```

`check_inputs.py` 的无参数检查需要包内 HSV 和 BoVW 特征。新文件可用 `python code/handoff.py food101 val logits artifacts/food101/val/transfer_logits.npz` 检查。按实际文件改数据集、划分、类型和路径。

| 输出类型 | 文件内容 | 验证集形状 |
|---|---|---|
| `feature` | `X`，每张图一行 | Food-101 为 672 × 特征维数，Imagenette 为 1,420 × 特征维数 |
| `margin` | `scores`，单路、早融、后融的决策分数 | 672 × 6 或 1,420 × 10 |
| `logits` | `scores`，原深度分支或融合头的分类输出 | 672 × 6 或 1,420 × 10 |
| `probability` | `scores`，06 概率融合，每行和为 1 | 672 × 6 或 1,420 × 10 |

写入时使用 [handoff.save](code/handoff.py)，读入时使用 `handoff.load`。矩阵用 float32，按 `sample_id` 对齐，分数列按 `label_id` 排列。训练集和测试集的行数见下表。

### 获取原图

- **已有解包图片**　直接运行 `python code/check_project.py --raw-root "/已有的/code/data/raw"`，后续脚本用相同的原图目录。
- **已有两份 tgz**　运行 `python code/setup_data.py "/存放两个tgz的目录"`，会检查摘要并解压到 data/raw。
- **从 GitHub 下载**　运行 `python code/get_data.py` 下载两个原包并验证解压。只取原件时加 `--download-only`。已存在原图时不重复解压。

后两种方式解压后运行 `python code/check_project.py --raw-root data/raw`。脚本检查清单中的每一条图片路径，不执行训练。已有 PJ3 权重可运行 `python code/check_project.py --weights "/本地权重目录"`。

| 原包直接下载 | 类数 | 训练 | 验证 | 测试 |
|---|---:|---:|---:|---:|
| [Food-101 六类](https://github.com/geniusLouis/PJ4/releases/download/course-data/PJ2--food_101_dataset.tgz) | 6 | 3,828 | 672 | 1,500 |
| [Imagenette 320px](https://github.com/geniusLouis/PJ4/releases/download/course-data/PJ2--imagenette2-320.tgz) | 10 | 8,049 | 1,420 | 3,925 |

[固定划分](data/splits) · [原包 SHA-256](data/archives.sha256) · [权重摘要](data/checkpoints.csv) · [课程指导 ZIP 原件](https://github.com/geniusLouis/PJ4/releases/download/course-data/PJ4-guide.zip)

原图在 Releases 中，普通 clone 不包含两份 tgz。训练、验证、测试按清单执行，Imagenette 原目录 val/ 对应最终测试。保持每个数据集的 sample_id 和类别顺序，按[交接规范](docs/handoff.md)传特征与分数。旧提交包没有本地模型权重、全量特征缓存和完整决策分数。需要原持有人导出或重建。

## 每个人怎么做

### 01 卢远卓 · 统一实验与单特征基线

- **实验已完成。** 核对 PJ2、PJ3 的清单、类别和像素重复，按 PJ3 划分重建全图 HSV 和 SIFT 词袋。在两个数据集分别训练 LinearSVC，用验证 Macro-F1 选择 C，保留各类决策分数和逐图预测。
- **交接。** 给 03、06 两路 `hsv_scores.npz`、`bovw_scores.npz`，给 03 同版 256 词词典。主对照沿用 [01 的输入摘要](results/01/val_inputs.csv)，新版词典另做对照。若需要原始 SIFT 描述子，由卢远卓从完整归档提供。
- **提交与收尾。** [代码](code/train_baselines.py)、[实验](results/01/) 和 [第 1 章](report/chapters/01.docx) 已合并。后续收齐各章、贡献说明和大文件，检查全组结果与报告表格一致，按课程模板汇总。

### 02 于智博 · 全局颜色与早期融合

- **已交付。** 于智博提交了两套数据的全图 HSV 训练与验证特征。卢远卓核对后发现首次交接矩阵与 01 有差异，采用 01 同版特征完成早融实验、代码和报告。请于智博核对第 2 章对首次交接的描述及贡献说明，有修订时另开 PR。
- **实验与交接。** 全图 HSV 1,024 维与 BoVW 256 维拼接，比较直接拼接、各自 L2 归一化和加权拼接。分区颜色单列。交给 03、06 的 `early_scores.npz` 对应 1,280 维主模型，后续统一比较用表 2-6。
- **提交。** [提取](code/extract_hsv.py)、[融合](code/early_fusion.py)、[实验](results/02/) 和 [第 2 章](report/chapters/02.docx) 已合并。复核时运行 `python code/verify_02.py`，核对逐图预测与报告中的准确率、Macro-F1 和错误分析。

### 03 杨晓芳 · 局部词袋与后期融合

1. **先做后融。** 在 `code/late_fusion.py` 读取两套数据的 `val/hsv_scores.npz` 和 `val/bovw_scores.npz`。按样本和类别对齐，每张图分别标准化两路分数，处理零方差。比较等权、按 0.1 步长遍历 HSV 权重和类别排名投票。预先写清并列处理规则，检查权重 0、1 能还原各自单路预测。
2. **做词袋对照。** 在 `code/build_bovw.py` 复用单图 SIFT 描述子或从原图重提。每图至多 128 个，词典仅用 train 的最多 10 万个描述子拟合。比较 128 词与 256 词的验证分数和提取耗时。Food-101 词频用 L1，Imagenette 用 L2。保留零关键点样本。主对照沿用 01 的 256 词输入，另建词典的结果单列，文件加后缀。
3. **交接。** 先把两套 `val/late_scores.npz` 给郑周锐，锁定后再交 `test/late_scores.npz`。向卢远卓交词典、实际使用的描述子与索引、词袋、配置及摘要。早融分数只用来比较效果。
4. **提交。** 两个脚本、`results/03/` 的 `late_search.csv`、权重曲线、逐图预测和混淆矩阵，以及 `report/chapters/03.docx`（建议 6–7 页）。解释 SIFT、词典、标准化和排名规则，比较两种单路、早融与后融的逐类结果，分析纠正与退化的样本。

### 04 张帅宇 · 迁移模型与多层深度融合

1. **先交两份输入。** 核对两个 `*_transfer_best.pt` 的 SHA-256，优先使用 PJ3 原训练权重。写 `code/export_transfer.py`，按下文统一预处理，导出 layer4 池化特征 `transfer_l4.npz`（512 维）和原分类头的 `transfer_logits.npz`。把 train、val 的 layer4 给竺钱成，val 的 logits 给郑周锐。再导出 layer3 的 `transfer_l3.npz`（256 维）。
2. **做多层实验。** 在 `code/multilevel_fusion.py` 比较原迁移头、单独重训 layer3 或 layer4 的分类头、768 维拼接和投影后门控求和。冻结骨干，核对 BatchNorm 缓冲区，保持训练预算一致，主方案跑三个种子。
3. **交接与提交。** 给郑周锐两套 `multilevel_scores.npz` 及原始 logits，先 val 后 test，另把测试 layer4 给竺钱成。提交两个脚本、`results/04/` 的消融表、曲线、参数量、耗时和逐图预测，以及 `report/chapters/04.docx`（建议 6–7 页）。说明池化、冻结及层级互补，区分重训分类头与融合的收益，讨论预训练类别重叠。

### 05 竺钱成 · 双分支深度融合

1. **先交自己的分支。** 核对两个 `*_scratch_best.pt` 的 SHA-256，写 `code/export_scratch.py`。用 `model.backbone(images)` 得到 512 维 `scratch.npz`，用原分类头输出 `scratch_logits.npz`。先把验证 logits 给郑周锐。拿到 04 的 `transfer_l4.npz` 后按 ID 检查两路变换和类别顺序。
2. **做双分支实验。** 在 `code/deep_fusion.py` 冻结两套骨干，比较单路重训分类头、1,024 维拼接加 MLP、双路投影后固定等权和可学习门控。门控对照保持相同投影与训练预算，用验证集选最佳轮次，主模型跑三个种子，汇报均值和波动。
3. **交接与提交。** 给郑周锐 `scratch_logits.npz`、`deep_scores.npz`，先 val 后 test。提交两个脚本、`results/05/` 的训练曲线、消融、门控分布及逐图结果，以及 `report/chapters/05.docx`（建议 6–8 页）。解释前向计算、交叉熵、优化器和选模，分析两路互补性与失败情况。

**04、05 统一深度输入。** 先用 `python code/check_project.py --weights "本地权重目录"` 核对 [权重摘要](data/checkpoints.csv)。同名文件有不同来源，原权重缺失时联系杨晓芳核对复现权重，必要时按 [PJ3 说明](previous/pj3/README.md) 重训。两边先约定权重来源，记录摘要。导出缓存时三个划分均用 [PJ3 的 build_transform("val")](previous/pj3/code/dataset.py)，固定中心裁剪、关闭随机增强和 shuffle，使用 eval 和 inference_mode。

### 06 郑周锐 · 深度决策融合与总对比

1. **先做评测。** 写 `code/compare_all.py`，读取 [PJ3 历史逐图结果](previous/pj3/results/reproduction/evaluation/) 核对四种方法的正确数。读取 01、02 的三路分数，验证 ID、类别列和指标计算。历史硬标签只用于复核。
2. **做概率融合。** 写 `code/ensemble.py`，用 04 的 `transfer_logits.npz` 和 05 的 `scratch_logits.npz` 分别做 softmax。比较等权平均、验证集加权及温度缩放，记录校准数据和参数。先交两套 `val/ensemble_scores.npz`，参数锁定后再交 test。
3. **汇总。** 收到 03 的 `late_scores.npz`、04 的 `multilevel_scores.npz` 和 05 的 `deep_scores.npz` 后，按同一图像比较单路、早融、后融、多层、双分支和概率融合。用同一对深度权重比较 05 与 06。按图配对统计纠正数、新增错误数、净增和准确率差的 95% 区间，固定种子重采样 2,000 次。
4. **提交。** 两个脚本、`results/06/` 的 `overall.csv`、`per_class.csv`、`paired.csv`、逐图结果和错例图，以及 `report/chapters/06.docx`（建议 6–7 页）。报告解释概率校准、各方法收益与计算成本，结合纠正、退化和共同失败的原图写总分析。总表和结论交卢远卓。

## 每章提交前核对

- [ ] **实验**　两套数据都完成。只在 train 拟合，在 val 用 Macro-F1 选参，锁定后按固定 test 清单评价。记录特征版本、配置、权重摘要、种子、设备、耗时和复现命令。
- [ ] **交接**　大文件按 `artifacts/<dataset>/<split>/<文件名>` 和 `runs/<章号>/` 分目录保存。特征先发 train 和 val，分数先发 val。测试完成再补 test。组内发送时附文件名、形状、SHA-256 和生成命令。大文件、权重、原图和本地环境留在组内。
- [ ] **代码和结果**　`code/` 下提交可运行的个人脚本，`results/<章号>/` 下提交说明、选参表、指标、逐类 F1、混淆矩阵、图表和逐图 CSV。逐图表用 `sample_id,y_true,y_pred`，按清单原顺序。
- [ ] **Word 报告**　每章单独提交 `report/chapters/<章号>.docx`，第 3–6 章分别用 `03.docx`、`04.docx`、`05.docx`、`06.docx`。黑色宋体，图表按章编号，写明旧方法的不足与改进、函数原理、关键代码、验证选参、两套测试结果、对照、错例、局限和复现步骤。另在 PR 写一句本人本次实际贡献，供封面脚注使用。
- [ ] **GitHub**　个人分支推送后向 `main` 发 PR。检查 Files changed 中同时有代码、结果和本章 Word，发群里说明 PR 链接、交接文件和接收人。只提交自己负责的文件。

以第 3 章为例，完成以上内容后在仓库根目录运行。其他同学按上方任务替换脚本、编号和分支。

```bash
git status --short
git add -- code/build_bovw.py code/late_fusion.py results/03/ report/chapters/03.docx
git diff --cached --stat
git commit -m "Complete chapter 3 BoVW experiments, late fusion and report"
git push -u origin pj4/03-late-fusion
```

在 [GitHub 新建 PR](https://github.com/geniusLouis/PJ4/compare) 选择 base 为 `main`，compare 为个人分支。PR 描述写两套数据的结果、运行命令、实际贡献和大文件交接情况。

## 前期项目与交付

- [PJ2 代码、统计与报告](previous/pj2) · [PJ3 代码、划分与报告](previous/pj3) · [四种历史基线](previous/pj3/results/reproduction/comparison/summary.csv)。PJ3 第 5、6 章对应重训评测，历史结果只作参照。
- 最终以[原封面](report/cover-template.docx)为准，在第一页脚注写六人本次实际贡献。上传文件名、三次作业的代码和特征文件要求详见[提交核对表](report/README.md)。

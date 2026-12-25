# PJ4 图像分类与特征融合

复旦大学智能信息处理 · 组 **2-2** · 2027 年 1 月 7 日 23:59 前由一人上传 Elearning

本项目比较两类融合。传统方法在分类前拼接 HSV 与 SIFT 视觉词袋，在分类后合并决策分数。深度方法比较 ResNet-18 多层特征、双分支门控与概率融合。对照使用固定测试清单，以验证集选择参数。

**[实验计划与时间表](docs/plan.md) · [文件交接表](docs/handoff.md) · [下载原图和指导包](https://github.com/geniusLouis/PJ4/releases/tag/course-data) · [封面原件](report/cover-template.docx) · [报告要求](report/README.md) · [课件与论文](references/README.md)**

## 六人任务

点击姓名查看个人任务页，包含开工顺序、旧代码入口、待写脚本、对照实验、收发文件、完成标准和报告范围。编号对应报告章节，可以并行开工。

| 章节与负责人 | 先独立完成 | 收到输入后完成 | 首次交接 |
|---|---|---|---|
| [01 卢远卓](docs/tasks/01.md) | 核查划分和读取异常、统一评价 | 接 02、03 的特征，重训单路 LinearSVC，导出各类分数 | 12/25 接口，12/29 分数给 03、06 |
| [02 于智博](docs/tasks/02.md) | 全图 HSV 与分区颜色 | 接 03 词袋，做直接、归一化与加权拼接 | 12/28 HSV 给 01 |
| [03 杨晓芳](docs/tasks/03.md) | 从 SIFT 构建本次训练词典 | 接 01 两路分数，做标准化、加权、排名融合 | 12/28 BoVW 给 01、02 |
| [04 张帅宇](docs/tasks/04.md) | 核对迁移权重，导出 layer3、layer4 与 logits | 比较单层、多层和投影融合 | 12/28 特征给 05，分数给 06 |
| [05 竺钱成](docs/tasks/05.md) | 导出从头训练的特征与 logits | 接 04 的 layer4，比较拼接、固定和可学习门控 | 12/28 分数给 06 |
| [06 郑周锐](docs/tasks/06.md) | 用历史逐图表验证比较程序 | 接 04、05 的 logits 做概率融合，再接全组结果做配对分析 | 12/28 核对历史，1/4 交总表 |

**组内节点**　12 月 31 日前完成传统融合验证，1 月 2 日前锁定各组参数，1 月 3–4 日统一测试并完成个人章节，1 月 5–6 日复现检查、汇报演练与打包。

**第 1 章交接**　[实验结果与复现说明](results/01/) · [Word 章节](report/chapters/01.docx)。安装依赖后运行 `python code/check_inputs.py --restore val` 可直接恢复两套数据的 HSV 和 BoVW 验证分数。本章从原图独立重建特征，早期融合请先核对输入矩阵。

## 运行起点

使用 Python 3.12，在仓库根目录执行。把 01 改为自己的两位编号。启动检查只需要 Python 标准库，缺少其他人的新产物时会列出待接收文件。

```bash
git clone https://github.com/geniusLouis/PJ4.git
cd PJ4
python code/start.py 01
```

建议在虚拟环境中运行 `python -m pip install -r requirements.txt`。macOS 可将 python 换成 python3.12，Windows 可用 py -3.12。现有脚本负责下载、清单复核和文件交接，任务页标注的算法由对应成员编写。[results/](results/) 只记录 PJ4 实测结果。

### 获取数据，任选一种方式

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

## 前期项目与交付

- [PJ2 代码、统计与报告](previous/pj2) · [PJ3 代码、划分与报告](previous/pj3) · [四种历史基线](previous/pj3/results/reproduction/comparison/summary.csv)。PJ3 第 5、6 章对应重训评测，历史结果只作参照。
- 每人从最新 main 建立分支，例如 `git switch -c pj4/01-baselines`。在 code/ 实现自己的算法，提交对应结果目录与个人 Word 章节。推送分支后向 main 提交 PR，交接时附运行命令与文件校验值。大文件私下交接，不提交本地环境或账号信息。
- 最终以[原封面](report/cover-template.docx)为准，在第一页脚注写六人本次实际贡献。上传文件名、三次作业的代码和特征文件要求详见[提交核对表](report/README.md)。

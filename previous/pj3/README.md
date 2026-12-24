# PJ3 深度图像分类

复旦大学智能信息处理课程项目，组 2-2。使用 Python、PyTorch 和 torchvision，对 Food-101 六类子集及 Imagenette 320px 进行端到端分类，并与 PJ2 的 HSV 全局特征、SIFT 视觉词袋局部特征对照。

提交截止为 2026 年 12 月 23 日 23:59。由一位组员提交 `Project3-2-2.docx`。课程安排于 12 月 24 日分组汇报，本组汇报轮次按课程安排执行。

## 数据与启动

| 数据集 | 类别 | 训练 | 验证 | 测试 |
| --- | ---: | ---: | ---: | ---: |
| Food-101 课程子集 | 6 | 3828 | 672 | 1500 |
| Imagenette 320px | 10 | 8049 | 1420 | 3925 |

在 PJ2 官方训练池内按类别、种子 42 抽取约 15% 作验证。原测试集样本全部保留，Imagenette 课程包的 `val/` 仍对应最终测试，PJ3 的 `val` 是另从原 `train/` 取出的验证子集。固定清单在 `data/splits/`，路径相对 `data/raw/`。标签 ID 从 `data/*_labels.csv` 读取；后续实验按清单执行。

从 Elearning 下载同 PJ2 的 `PJ2--food_101_dataset.tgz` 和 `PJ2--imagenette2-320.tgz`。公开仓库提供校验值、清单和准备脚本。原图从课程渠道获取。来源见 [ETH Zurich Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) 与 [fastai Imagenette](https://github.com/fastai/imagenette)。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python code/setup_data.py "/存放两份课程压缩包的目录"
python code/prepare_splits.py
```

数据已解包时直接运行第二个脚本即可。队内在实验记录里注明 Python、Torch、Torchvision、设备和随机种子。GPU、Apple MPS、CPU 按实际设备选用。

## 实验协议

- 主对照为随机初始化 ResNet-18、端到端训练，两套数据各自训练分类头和骨干。同一验证划分按 Macro-F1 选 checkpoint，测试只评估选定模型。训练可用随机裁剪和水平翻转，验证和测试使用确定性变换。
- 迁移对照使用 [Torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) 的固定 ImageNet 权重，冻结骨干并训练线性分类头。Imagenette 源自 ImageNet，迁移结果单列，说明预训练类别重叠和样本级重合未经排查。两种深度方案同时改变初始化和可训练参数范围，不能将差值只归因于某一因素。
- 测试输出统一为 `sample_id,y_true,y_pred`。准确率、Macro-F1、逐类 F1、混淆矩阵都基于官方测试清单。PJ2 快照位于 `results/pj2/`，来自第 3、5、6 章。对比时注明 PJ2 与 PJ3 的训练预算和预训练差异。Food-101 在 PJ2 发现一对跨划分像素相同的样本，主结果保留原划分并在局限中说明。

## 分工与交接

| 建议交付 | 成员 | 接收 | 实现与交付 | 报告 |
| --- | --- | --- | --- | --- |
| 12 月 6 日 | 卢远卓 | 固定清单、两份课程包 | `dataset.py`。实现 PyTorch Dataset 和 DataLoader，核对划分与标签、变换输出和批次形状，提交数据核对表及样本预览 | 1 数据与加载 |
| 12 月 9 日 | 于智博 | 数据加载接口及变换设置 | `models.py`。接入随机及预训练 ResNet-18、替换分类头，验证输出维数与冻结状态，记录参数量并跑小批前向与反向 | 2 网络与特征 |
| 12 月 12 日 | 竺钱成 | 数据加载与模型工厂 | `train_end_to_end.py`。在两套数据训练随机初始化模型，按验证 Macro-F1 保存最佳 checkpoint，记录曲线与选参依据 | 3 端到端训练 |
| 12 月 15 日 | 张帅宇 | 数据、模型工厂与第 3 章训练设置 | `train_transfer.py`。实现冻结骨干和线性头训练，核查骨干参数与 BatchNorm 状态，提交两套数据的曲线和 checkpoint 配置 | 4 迁移学习 |
| 12 月 18 日 | 杨晓芳 | 两种模型的验证最优 checkpoint | `evaluate.py`。统一评估四组深度实验，提交逐图预测、总体与逐类指标、混淆矩阵，核对官方测试覆盖 | 5 测试评估 |
| 12 月 21 日 | 郑周锐 | 第 5 章预测与 PJ2 基线 | `compare_results.py`。汇总四条方法在两套数据的表现，比较逐类结果和典型错例，说明预训练与训练预算差异 | 6 方法比较 |

每位成员提交自己的脚本、可复现命令和对应章节。大体积 checkpoint 放本地或通过组内渠道交接，同时在 Git 记录配置与文件名。按顺序从最新主分支接力，一次由一人编辑 `report/Project3-2-2.docx`。12 月 22 日做全组复核，报告中的已有函数须说明工作原理。

## 第 1 章数据接口

完成解包后，在仓库根目录运行：

```bash
python code/audit_data.py
# 另存两套课程图的样本预览到本地 runs/ 目录
python code/audit_data.py --preview-dir runs/chapter1-preview
```

审计重新解码全部清单图像、校验 PJ2 原测试集及其顺序，检查训练和验证的并集、逐类数量、解码尺寸、跨集合完全一致像素及首批张量。结果位于 `results/data_audit/`。像素审计按应用 EXIF 方向后的 RGB 和宽高计算 SHA-256，能复核完全相同的解码结果。主实验保留课程指定测试划分。

后续训练脚本放在 `code/`，可直接导入以下接口：

```python
import torch
from dataset import build_dataloaders

torch.manual_seed(42)
loaders, class_names = build_dataloaders(
    "food101", batch_size=32, num_workers=0, seed=42, splits=("train", "val"),
)
images, targets, sample_ids = next(iter(loaders["train"]))
num_classes = len(class_names)
```

- 数据集参数为 `food101` 或 `imagenette`。按标签清单的 `label_id` 解释 `class_names`，混淆矩阵和预测导出沿用这一映射。评估入口可传 `splits=("test",)`，验证和测试按清单顺序返回样本。
- `images` 的形状为 `(B, 3, 224, 224)`，默认 float32；`targets` 为形状 `(B,)` 的 int64 类别索引；`sample_ids` 与批次一一对应，用于复核测试覆盖和对齐 PJ2 结果。
- 训练采用随机面积裁剪与水平翻转；验证和测试采用短边缩放至 256 再中心裁剪 224。三个集合均按固定的 ImageNet RGB 均值和标准差归一化。同一预处理用于两种深度路线。
- 加载器用各自的 `torch.Generator` 初始化采样及 worker；`num_workers=0` 时训练变换使用主进程的 PyTorch 随机数，请在程序入口调用 `torch.manual_seed(seed)`。重现实验需同时记录种子、设备与 worker 数。默认 `drop_last=False`，验证与测试包含尾批。
- 如在 CUDA 环境加载输入，可按设备设置 `pin_memory=True`。macOS 下启用多 worker 时，请把训练程序入口放进 `if __name__ == "__main__":`。

## 第 3 章端到端训练与权重交接

安装仓库依赖并按第 1 章准备原图，在仓库根目录执行以下命令。默认按 Food-101、Imagenette 的顺序分别训练，也可追加 `--dataset food101` 或 `--dataset imagenette` 运行一套。复用 PJ2 时追加 `--raw-root "PJ2 项目中的 code/data/raw 目录"`。

```bash
python code/train_end_to_end.py --device cuda --epochs 10 --workers 4
```

- 各数据集独立设置 PyTorch 种子 42，沿用第 1 章的固定训练、验证划分与图像变换。批量 64，保留尾批，训练与验证分别使用 4 和 2 个常驻 worker。CUDA 使用 BF16 自动混合精度，CPU 可用 `--device cpu --workers 0` 运行 FP32。设备、worker 数与库版本变化可能影响数值。
- 第 2 章模型工厂随机初始化 ResNet-18，全参数参与训练。使用交叉熵和 AdamW，初始学习率 0.001，权重衰减 0.01，按轮余弦退火，周期 10，最低学习率 0.00001。每轮验证时关闭梯度并切换到 eval，验证 Macro-F1 严格升高时保存，平分取最早轮次。
- `results/end_to_end/{dataset}/` 下的 `history.csv` 记录各轮学习率、损失、准确率、Macro-F1 和训练加验证耗时（含加载和首轮进程启动）。训练指标汇总该轮各批更新前的输出，验证指标使用轮末同一模型。曲线见 `curves.png`，环境、样本数、选中轮次、文件名和 SHA-256 见 `summary.json`。
- 交接文件为 `runs/food101_scratch_best.pt` 与 `runs/imagenette_scratch_best.pt`，按组内约定单独传递。第 4 章可沿用训练预算和验证规则。第 5 章收到文件后，核对相应摘要的 SHA-256，再在 code/ 下按如下方式加载。分类头顺序使用第 1 章返回的 class_names，测试预测由第 5 章统一生成。

```python
import torch
from models import build_model

checkpoint = torch.load(path, map_location="cpu", weights_only=True)
assert tuple(checkpoint["class_names"]) == tuple(class_names)
model = build_model(len(class_names), pretrained=False, freeze_backbone=False)
model.load_state_dict(checkpoint["model_state_dict"], strict=True)
model.to(device).eval()
```

## 第 4 章迁移学习与权重交接

安装仓库依赖并按第 1 章准备原图，在仓库根目录执行以下命令。默认按 Food-101、Imagenette 的顺序分别训练，也可追加 `--dataset food101` 或 `--dataset imagenette` 运行一套。复用 PJ2 时追加 `--raw-root "PJ2 项目中的 code/data/raw 目录"`。若当前训练环境未安装 `matplotlib`，可追加 `--no-plot`，再使用带 `matplotlib` 的 Python 运行 `--plot-only` 生成曲线图。

```bash
python code/train_transfer.py --device cpu --epochs 10 --workers 4 --threads 8
# 若训练环境有 CUDA 且支持 BF16，可改为 --device cuda
# 单独重绘曲线（仅需 matplotlib）：
python code/train_transfer.py --plot-only
```

- 沿用第 1 章固定训练、验证划分与图像变换，以及第 3 章训练预算与选模规则：种子 42、批量 64、10 轮、交叉熵损失、AdamW（初始学习率 0.001，权重衰减 0.01）、余弦退火（`T_max=10`，最低学习率 0.00001），按验证 Macro-F1 严格升高选模（平分取最早轮次）。
- 第 2 章模型工厂加载 `ResNet18_Weights.IMAGENET1K_V1` 权重并冻结全部骨干参数（11,176,512 个参数），仅向 AdamW 传入新建线性分类头参数（Food-101 为 3,078，Imagenette 为 5,130）。训练前、每轮 `eval -> train` 切换后及训练结束时均显式核查：20 个 `BatchNorm2d` 层全部保持 `eval` 模式，60 个骨干参数张量均无梯度且逐位不变，60 个骨干缓冲区（含运行均值/方差）逐位不变，线性头权重与偏置均正常更新。
- 实测在无 GPU 的 Linux 环境（CPU FP32，8 线程，PyTorch 2.8.0+cu128，torchvision 0.23.0+cu128）完成。`results/transfer/{dataset}/` 下的 `history.csv` 记录逐轮学习率、损失、准确率、Macro-F1 与耗时，`curves.png` 为训练与验证曲线，`summary.json` 记录完整配置、`integrity_check` 核查结果、选中轮次、checkpoint 文件名及 SHA-256。
- 交接文件为 `runs/food101_transfer_best.pt` 与 `runs/imagenette_transfer_best.pt`（本地保存，不入 Git）。第 5 章收到文件后，核对相应摘要的 SHA-256，再在 `code/` 下离线恢复（`pretrained=False, freeze_backbone=True`）并加载权重：

```python
import torch
from models import build_model

checkpoint = torch.load(path, map_location="cpu", weights_only=True)
assert tuple(checkpoint["class_names"]) == tuple(class_names)
model = build_model(len(class_names), pretrained=False, freeze_backbone=True)
model.load_state_dict(checkpoint["model_state_dict"], strict=True)
model.to(device).eval()
```

## 第 5 章统一测试评估

第 5 章使用 2026-12-20 在本机独立重训的四份 ResNet-18 权重。第 3、4 章的原始日志不变。本次调用两章原有的 train 函数，采用同一划分、种子 42、批量 64、10 轮和验证 Macro-F1 选模，在 CPU 上用 FP32 运行。第 3 章原训练使用 GPU BF16。两次端到端训练的验证分数有差别，两套迁移实验的 10 轮验证 Macro-F1 均与原记录一致。早先四层 CNN 的补充结果不计入第 5 章。

本次报告对应的结果在 `results/reproduction/`。两个 `*_paired.csv` 文件分别按 sample_id 对齐 HSV、SIFT 词袋、端到端及冻结迁移的预测。交接时使用 `evaluation/summary.csv` 中的测试分数，各模型的 `history.csv` 只含训练与验证记录。权重留在本机 `runs/repro_20261220_203333/runs/`，不提交 Git。原组检查点交接后请另行评估，勿覆盖本次独立重训的记录。

### 本机已安装环境

以下命令从仓库根目录执行。复核时无需重装或重训。离线环境为 Python 3.12.16、torch 2.8.0+cpu 和 torchvision 0.23.0+cpu，预训练初始权重存放在此机器的项目工作目录中。

```powershell
$python = "..\.work\venv\Scripts\python.exe"
$env:TORCH_HOME = (Resolve-Path "..\.work\torch").Path
$raw = "..\..\PJ2\PJ2-Image-Classification\code\data\raw"
$base = "runs/repro_20261220_203333"
& $python code/evaluate.py --raw-root $raw --base $base --device cpu
& $python code/chapter5.py --base $base
# 独立核对四份检查点、逐图预测和混淆矩阵，并与 PJ2 预测配对
& $python code/verify_reproduction.py --base $base --pj2-results "..\..\PJ2\PJ2-Image-Classification\code\results"
# 四条路线配对比较，并按已提交的 results/reproduction 重建报告第 6 章
& $python code/compare_results.py --base results/reproduction
& $python code/chapter6.py --base results/reproduction
# 需要再次独立训练时，另行运行下面这条命令。使用新目录保存。
# & $python code/reproduce.py --device cpu --threads 8 --workers 4 --raw-root $raw
```

### Windows 本地复现

在包含本 README 的目录打开 PowerShell。每次选择下列一种模式。脚本优先使用本机的 PJ2 原图，也可通过 -RawRoot 指定原图根目录，或通过 -Python 指定 Python 3.12 可执行文件。首次运行需要联网安装依赖，重训还需要下载 ImageNet 初始权重。

```powershell
# 暂无原始权重时，独立训练、测试并生成报告副本
.\run_chapter5.ps1 -Mode Reproduce
# 仅对随机初始化的训练批次比较 CPU 与可用的 Intel XPU
.\run_chapter5.ps1 -Mode Benchmark
# 已拿到四个原始权重时，用 CPU 评估并生成报告副本
.\run_chapter5.ps1 -Mode Group
```

Reproduce 模式复用两份训练脚本的 train 函数，使用单独的 runs/repro_时间戳/ 文件夹保存训练日志、权重、测试结果和报告。内存中的同一组训练图片预热一批，再测三批前向、反向、优化器更新和指标统计。该小样本测速不含读取文件的时间，也不代表完整训练速度。如没有可用 XPU 或安装 XPU 版失败，可在命令后加 -Device cpu。仅有原始权重时不需要重新下载骨干参数。

原组环境为 PyTorch 2.8.0、torchvision 0.23.0，端到端使用 CUDA BF16，迁移使用 CPU FP32。本地复现使用实际安装的依赖和 FP32，固定种子 42、训练批量 64、10 轮、4 个训练 worker 和 2 个验证 worker。两次结果应分开报告。具体版本见训练摘要，设备探测与测速见 benchmark.json。评估时直接加载原权重与重新训练得到权重对应不同的实验来源。

### 手动评估与验证

已安装依赖时可直接使用下面的命令。生成 Word 副本另需 python-docx。评估前检查权重哈希、选中轮次、类别顺序、划分和模型配置。缺失检查点会终止正式测试。

```powershell
$pj2 = "..\..\PJ2\PJ2-Image-Classification\code"
$raw = "$pj2\data\raw"
python code/evaluate.py --audit-only --raw-root $raw
python code/check_evaluation.py --pj2-results "$pj2\results"
python code/evaluate.py --raw-root $raw --device cpu
python code/chapter5.py
python code/compare_results.py --base results/reproduction
python code/chapter6.py --base results/reproduction
```

results/evaluation/audit.json 记录本次数据核验当时的权重状态，pj2_check.csv 记录四组传统方法复算。使用组员原始权重评估后，结果将写入 results/evaluation/summary.csv。本次重训的结果见 results/reproduction/evaluation/summary.csv。各数据集的 scratch 与 transfer 目录分别包含 predictions.csv、per_class.csv、metrics.json、confusion_counts.csv、confusion_row.csv、confusion.png 和 run.json。逐图文件使用 sample_id,y_true,y_pred，标签是与 PJ2 一致的类别名称。每组逐行比对原始编号、标签与顺序后才导出。报告副本名为 Project3-2-2-evaluated.docx，仅重建第 5 章，请确认训练来源与第 3、4 章一致后再合并。

### 独立轻量 CNN 补充实验

```powershell
$env:OPENBLAS_NUM_THREADS = "2"
python code/supplement_cnn.py --raw-root $raw
python code/check_evaluation.py --pj2-results "$pj2\results" --supplement runs/supplement
```

使用 Python 3.12、NumPy 2.3.5、CPU。对每套数据分别初始化，每轮在验证集选模，随后用最佳参数在原测试清单推理。参数存放在 runs/supplement/{dataset}/best.npz，逐图预测、训练记录、分类指标和矩阵见 results/supplement/。如要保留原补充权重，重跑时用 --out 指定新目录。这些补充结果仅用于早期验证流程。当前报告第 5 章仅使用 ResNet-18 的评估结果。

## 第 6 章四条路线的比较与错例

郑周锐负责 `compare_results.py` 和第 6 章。比较对象是 PJ2 的 HSV 颜色直方图、SIFT 视觉词袋，以及本报告第 3、4 章的随机初始化与冻结迁移 ResNet-18。四条路线共享 `data/*_split.csv` 中的官方测试行；Food-101 为 1,500 张，Imagenette 为 3,925 张。当前报告使用 `results/reproduction` 中第 5 章的预测，传统预测来自已核对的 PJ2 快照。

在仓库根目录运行：

```powershell
python code/compare_results.py --base results/reproduction
python code/chapter6.py --base results/reproduction
```

- `compare_results.py` 读取 `evaluation/*_paired.csv`，逐行核对 `sample_id`、真实标签和预测类别，再与 `results/pj2/` 的总体汇总及第 5 章 `evaluation/summary.csv` 核对 Accuracy、Macro-F1 和正确数。它不重新读取原图，也不加载权重。
- 输出默认写到 `results/reproduction/comparison/`：`summary.csv`（四条路线总体指标，含相对 SIFT 的差值）、`per_class.csv`（全部逐类精确率、召回率与 F1）、`pairwise.csv`（每对方法的互斥正确情况）、`confusions.csv`（全部非对角混淆计数）、`examples.csv`（按固定类别规则选出的代表例子）、`summary.json`、`metadata.json` 和 `overall_metrics.png`；另有两张可作为课堂材料的逐类 F1 柱状图。
- 配对检查包含恒等式：仅 B 正确数减仅 A 正确数等于两种方法的正确数之差。总体与逐类指标由原始计数独立计算，不调用指标库。
- `chapter6.py` 只重建报告最后一个一级标题之后的内容，先确认第 6 章是最后一章，再在临时文件中保存并用 python-docx 复核标题和占位符，最后才替换目标文件。默认原地更新 `report/Project3-2-2.docx`；用 `--out` 可另存副本，`--source` 可指定其他报告副本。
- 报告第 6 章的图表来自上述 CSV/JSON 和 `overall_metrics.png`。原组权重和原图不随仓库公开；若改用其他评估根目录，先准备好对应的 `evaluation/*_paired.csv`，再用 `--base` 指向该目录。

比较器需要 `matplotlib`，报告章节需要 `python-docx`，二者均已列入 `requirements.txt`。第 6 章当前数据以第 5 章的 `results/reproduction` 为准；如第 5 章重新评估，需同步重跑本节的比较和章节重建。

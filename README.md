# PJ4 图像分类与特征融合 · 组 2-2

复旦大学智能信息处理课程。提交期限为 **2027 年 1 月 7 日 23:59**。本组以 PJ2 的颜色、局部特征和 PJ3 的两条 ResNet-18 路线为起点，在相同数据划分上评估早期融合、后期融合与深度融合。

## 核对实验输入

在仓库根目录使用 Python 3.12。第一条命令仅依赖标准库，可直接核对两个项目的划分、逐图预测和 8 份权重摘要。

```bash
python code/check_project.py
python code/setup_data.py "/两份课程tgz所在目录"
python code/check_project.py --raw-root data/raw
```

已有原图直接将最后一条命令中的路径换成 PJ2 的 code/data/raw。固定划分见 [data/splits](data/splits)，历史代码、结果和原始复现说明见 [PJ2](previous/pj2) 与 [PJ3](previous/pj3)。[权重核对清单](data/checkpoints.csv) 仅记录摘要。已有权重可用 `python code/check_project.py --weights "/本地权重目录"` 核对来源。

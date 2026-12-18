# DCPHA

[English](README.md) | [中文](README_zh.md)

**Deep Consistency-Preserving Hash Auto-encoders for Neuroimage Cross-Modal Retrieval**（深度一致性保持哈希自编码器，用于神经影像跨模态检索）的官方评测代码。

DCPHA 把配对的多模态神经影像（T1 加权结构磁共振 sMRI 与 PET）嵌到同一个汉明空间里，用哈希码检索临床上相关的扫描。模型由一对非对称自编码器和两个语义保持注意力分支组成，训练时同时优化多语义一致性损失和多流形相似性保持损失。

> Xinyu Wang, Xianhua Zeng. Deep consistency-preserving hash auto-encoders for neuroimage cross-modal retrieval. *Scientific Reports* 13, 2316 (2023).  
> https://doi.org/10.1038/s41598-023-29320-6 · https://www.nature.com/articles/s41598-023-29320-6  
> 论文 PDF 在 [`docs/`](docs/) 目录。

本仓库提供网络定义，以及用已发布权重计算 MRI→PET、PET→MRI 平均精度均值（mAP）的脚本。论文中的三阶段训练（编码器预训练、解码器预训练、联合微调）写在论文里，可供复现；当前代码只做评测。

## 方法

![DCPHA 网络结构](docs/figures/dcpha-architecture.png)

*图 1. DCPHA 由非对称自编码器和两个语义保持注意力分支组成。编码器提取各模态特征，解码器把特征映射到汉明空间。出自 Wang 与 Zeng，Scientific Reports 13, 2316 (2023)，图 1。*

每个模态的前向过程：

1. **特征编码器**（`FeatureLearningSubmodel`）：AlexNet 主干。卷积特征展平后，经过分类器得到 4096 维表示。一个线性的语义保持注意力分支把该向量映成 3 类预测。
2. **哈希解码器**（`HashcodeLearningSubmodel`）：线性层把 4096 维特征映成 `K` 比特码（`K ∈ {16, 32, 64, 128}`）。第二个注意力分支把哈希码映成 3 类预测。
3. **量化**：测试时取 `sign(哈希值)` 作为二值码。

检索距离为余弦距离。mAP 在全部返回结果上计算（`evaluate.topALL`），与论文一致。训练时最小化的目标为

```text
J = α J1 + β J2 + 量化正则项
```

`J1` 是多语义一致性（式 7）：编码器预测、哈希码预测和语义标签彼此对齐。`J2` 是多流形相似性保持（式 8）：在异质子流形和同质子流形上定义连续相似度。论文证明它等价于拉普拉斯特征映射嵌入。ADNI2 上取 `α = 0.3`、`β = 1.0`；OASIS3 上取 `α = 0.1`、`β = 1.0`。

## 目录

```text
DCPHA/
├── README.md                # English
├── README_zh.md             # 中文
├── model.py                 # DCPHA：AlexNet 编码器 + 哈希解码器 + 注意力分支
├── load_data.py             # 测试集读取（.mat → MRI、PET、三类标签）
├── test_model.py            # 哈希码推理
├── evaluate.py              # 全列表 mAP（余弦或 L2）
├── valid_model.py           # 评测 16/32/64/128 比特权重
├── data/                    # 测试 .mat（需自行放置，见下文）
├── pretrain_models/         # 预训练权重（需自行放置，见下文）
└── docs/                    # 论文 PDF
    └── figures/dcpha-architecture.png
```

## 环境

测试通过的版本：

| 包           | 版本           |
|--------------|----------------|
| Python       | 3.6            |
| PyTorch      | 1.8.1+cu101    |
| torchvision  | 0.9.1+cu101    |
| NumPy        | 1.18.5         |
| SciPy        | 与 NumPy 1.18 配套 |

权重是 `torch.save` 保存的完整 `nn.Module`，不是 `state_dict`。请用 PyTorch 1.8 加载。`valid_model.py` 在有 CUDA 时用 GPU，否则用 CPU。

```bash
pip install numpy==1.18.5 scipy "torch==1.8.1+cu101" "torchvision==0.9.1+cu101" -f https://download.pytorch.org/whl/torch_stable.html
```

更高版本的 PyTorch 只有在仍能反序列化 1.8 版 torchvision 里的 AlexNet 模块时才能打开这些文件。加载失败时请改用上表版本。

## 数据

论文在三个数据集上评测。本仓库的入口脚本默认跑 ADNI2 测试集。

| 数据集 | 论文中的用法 | 划分 |
|--------|----------------|------|
| ADNI2 | 来自 ADNI-2 的 300 对强配对 T1 加权 sMRI / PET 切片（共 600 张） | 训练 / 测试 = 8 / 2 |
| OASIS3 | 300 名受试者的 T1 加权 MRI 与 PET，强配对（共 600 张） | 训练 / 测试 = 8 / 2 |
| MIRFLICKR25K | 图文对，划分与特征沿用 DSCMR | — |

ADNI2 测试集放到：

```text
data/ADNI2/test_MRI.mat    # MATLAB 变量名 test_MRI
data/ADNI2/test_PET.mat    # MATLAB 变量名 test_PET
data/ADNI2/test_lb.mat     # MATLAB 变量名 test_lb，整数标签取值 {1, 2, 3}
```

`load_data.py` 把 `test_lb` 按 `label - 1` 转成 3 类 one-hot。每条样本是一张单切片，以 NHWC 存放；编码器在送入 AlexNet 前，把方形切片转置为 NCHW。

部分 ADNI2 测试样本：<https://pan.baidu.com/s/1SbiEetuQUcZz5pvHwIn0MQ>（提取码：`data`）。论文使用的处理后数据也可向通讯作者索取。ADNI 与 OASIS 的原始扫描受各自数据使用协议约束，本仓库不转分发。

## 预训练模型

从 <https://pan.baidu.com/s/1h8NNO9GKD1R1EDtC_Ty2Kw> 下载（提取码：`mxss`），放到：

```text
pretrain_models/DCPHA_ADNI2_16bits.pth
pretrain_models/DCPHA_ADNI2_32bits.pth
pretrain_models/DCPHA_ADNI2_64bits.pth
pretrain_models/DCPHA_ADNI2_128bits.pth
```

`valid_model.py` 按 `pretrain_models/DCPHA_{dataset}_{K}bits.pth` 读取。

## 评测

在仓库根目录执行：

```bash
python valid_model.py
```

脚本读取 `data/ADNI2/`，依次评测各比特长度，并打印：

```text
MRI → PET = 0.6600
PET → MRI = 0.6534
 Aver mAP = 0.6567
```

若另一套数据使用相同的 `.mat` 变量名，修改 `valid_model.py` 开头的 `dataset` 即可。批大小为 20，与论文一致。

论文中的训练设置（供复现）：Adam，批大小 20，迭代 500 次，初始学习率 `1e-6`，AlexNet 主干，单卡 Tesla V100。这些步骤以论文为准；本仓库提供的是评测入口。

## 结果

指标为全部返回近邻上的 mAP，距离为余弦相似度。**M→P** 表示以 T1 加权 MRI 为查询、在 PET 库中检索；**P→M** 为反向。数值来自论文。

**ADNI2**（表 2）。各比特长度上 DCPHA 的平均 mAP 均为最高。128 比特平均 mAP 为 0.6813，高于 CSQ（0.6428）、DPN（0.6297）和 DIHN（0.6127）。

| 比特 | M→P | P→M | 平均 |
|------|------|------|------|
| 16 | 0.6600 | 0.6534 | 0.6567 |
| 32 | 0.6732 | 0.6912 | 0.6822 |
| 64 | 0.6700 | 0.6857 | 0.6779 |
| 128 | 0.6827 | 0.6798 | 0.6813 |

**OASIS3**（表 3）：

| 比特 | M→P | P→M | 平均 |
|------|------|------|------|
| 16 | 0.6491 | 0.6541 | 0.6516 |
| 32 | 0.6495 | 0.6494 | 0.6495 |
| 64 | 0.6633 | 0.6388 | 0.6511 |
| 128 | 0.6335 | 0.6487 | 0.6411 |

**MIRFLICKR25K** 图文检索的平均 mAP（表 5）：16 / 32 / 64 / 128 比特分别为 0.7017 / 0.7049 / 0.7062 / 0.7060。

ADNI2 消融（表 4）每次去掉一项。DCHA 只保留多语义一致性，DPHA 只保留多流形相似性保持。各比特长度上二者都低于完整模型。例如 32 比特平均 mAP：DCHA 为 0.6436，DPHA 为 0.6275，DCPHA 为 0.6822。

## 引用

```bibtex
@article{wang2023dcpha,
  title   = {Deep consistency-preserving hash auto-encoders for neuroimage cross-modal retrieval},
  author  = {Wang, Xinyu and Zeng, Xianhua},
  journal = {Scientific Reports},
  volume  = {13},
  pages   = {2316},
  year    = {2023},
  doi     = {10.1038/s41598-023-29320-6}
}
```

## 联系

Xinyu Wang，重庆邮电大学计算机科学与技术学院。xiinyu.wang@foxmail.com

通讯作者：Xianhua Zeng，zengxh@cqupt.edu.cn

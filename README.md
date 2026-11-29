# 基于改进 YOLOv8n 的钢材表面缺陷检测

**Steel Surface Defect Detection with an Improved YOLOv8n (CCA + AIFI + CARAFE)**

在 YOLOv8n 的基础上引入三处改进：**CCA 注意力**、**AIFI Transformer 编码器**、**CARAFE 内容感知上采样**。在东北大学钢材表面缺陷数据集 NEU-DET 上，mAP@0.5 从 **75.8% 提升到 78.5%**，mAP@0.5:0.95 从 **44.2% 提升到 45.2%**；参数量仅 **3.76 M**，在 RTX 2080 Ti 上推理速度为 **69 FPS**。

> *English summary* — An improved YOLOv8n detector for six types of hot-rolled steel surface defects (NEU-DET). A cross coordinate attention (CCA) module is added to every C2f block, SPPF is replaced by the AIFI Transformer encoder layer from RT-DETR, and nearest-neighbour upsampling is replaced by CARAFE. The model raises mAP@0.5 from 75.8% to 78.5% over YOLOv8n with 3.76 M parameters. The code is a small plug-in for the official `ultralytics==8.1.29` package. The released checkpoints reproduce the logged validation metrics exactly.

![检测效果对比](results/figures/detection_compare.jpg)
<sub>上排 YOLOv8n，下排本文模型（验证集样例，置信度阈值 0.25）。龟裂（crazing）是最难的类别，两个模型都漏检了这张。</sub>

---

## 目录

- [项目亮点](#项目亮点)
- [方法](#方法)
- [实验结果](#实验结果)
- [快速开始](#快速开始)
- [仓库结构](#仓库结构)
- [文档](#文档)
- [致谢与许可](#致谢与许可)

## 项目亮点

- **完整的科研流程**：文献调研 → 数据处理 → 基线训练 → 模块改进 → 8 组消融实验 → 与 4 个经典检测器对比 → 可视化分析 → 英文论文。全过程见 [docs/01_项目历程.md](docs/01_项目历程.md)。
- **即插即用**：改进模块以插件形式注册到官方 ultralytics 中（[steeldet/register.py](steeldet/register.py)），不需要修改或 fork 框架源码。
- **结果可验证**：8 个模型配置的参数量与论文逐一吻合；用仓库代码加载原始权重，验证集上 ultralytics 指标与训练日志**完全一致**（见 [docs/05_实验与结果.md](docs/05_实验与结果.md#复现验证)）。
- **完整的实验记录**：每组实验的超参数、逐轮训练曲线、验证日志、对比模型的配置和训练日志都放在 [results/](results/) 中。

## 方法

```mermaid
flowchart LR
    subgraph Backbone
        direction TB
        I[输入 640×640] --> C0[Conv ×2]
        C0 --> B2[C2f + CCA]
        B2 --> C3[Conv] --> B4[C2f + CCA<br/>P3 80×80]
        B4 --> C5[Conv] --> B6[C2f + CCA<br/>P4 40×40]
        B6 --> C7[Conv] --> B8[C2f + CCA]
        B8 --> A9[<b>AIFI</b><br/>替换 SPPF<br/>P5 20×20]
    end
    subgraph Neck[Neck：FPN + PAN]
        direction TB
        U10[<b>CARAFE</b> ↑2] --> N12[Concat + C2f + CCA]
        N12 --> U13[<b>CARAFE</b> ↑2] --> N15[Concat + C2f + CCA]
        N15 --> D16[Conv ↓2] --> N18[Concat + C2f + CCA]
        N18 --> D19[Conv ↓2] --> N21[Concat + C2f + CCA]
    end
    A9 --> U10
    B6 -.-> N12
    B4 -.-> N15
    A9 -.-> N21
    N15 --> H[Detect 头<br/>P3 / P4 / P5]
    N18 --> H
    N21 --> H
```

| 改进 | 位置 | 作用 | 额外参数 |
|---|---|---|---|
| **CCA**（Cross Coordinate Attention） | 全部 8 个 C2f 的输出 | 通道注意力（SE）+ 由「行权重 × 列权重」构成的空间注意力，突出缺陷区域 | +24.5 K |
| **AIFI**（Attention-based Intra-scale Feature Interaction） | 替换主干末端的 SPPF | 在 20×20 特征图上做多头自注意力，建模全局上下文 | +625.5 K |
| **CARAFE**（Content-Aware ReAssembly of FEatures） | 替换颈部 2 个最近邻上采样 | 根据特征内容预测每个位置的重组核，上采样更好地保留细节 | +98.8 K |

原理和逐行代码讲解见 [docs/04_模型改进原理.md](docs/04_模型改进原理.md)。

## 实验结果

**环境**：RTX 2080 Ti · PyTorch 2.0.0 · CUDA 11.8 · ultralytics 8.1.29 · 输入 640×640 · batch 32 · 150 epoch · 从头训练
**数据**：NEU-DET 共 1800 张，按 7:2:1 划分为 1260 / 360 / 180 张，下表指标均在 **360 张验证集**上按 COCO 协议计算。

### 消融实验

| CCA | AIFI | CARAFE | Params | GFLOPs | FPS | AP<sub>50:95</sub> | AP<sub>50</sub> | AP<sub>75</sub> | AP<sub>S</sub> | AP<sub>M</sub> | AP<sub>L</sub> |
|:-:|:-:|:-:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| | | | 3.01 M | 8.1 | **185** | 44.2 | 75.8 | 45.9 | 42.4 | 37.3 | **56.8** |
| | ✓ | | 3.63 M | 8.4 | 108 | 43.5 | 76.6 | 43.9 | 45.4 | 38.4 | 46.9 |
| ✓ | | | 3.03 M | 8.1 | 92 | 44.5 | 76.8 | 44.6 | **50.1** | 39.0 | 54.0 |
| | | ✓ | 3.10 M | 8.5 | 130 | 44.5 | 76.6 | 42.6 | 40.9 | 38.0 | 54.6 |
| ✓ | ✓ | | 3.66 M | 8.4 | 73 | 44.9 | 77.0 | 46.8 | 47.1 | 38.8 | 53.2 |
| | ✓ | ✓ | 3.73 M | 8.8 | 95 | 44.5 | 77.4 | 47.0 | 43.9 | 37.2 | 55.0 |
| ✓ | | ✓ | 3.13 M | 8.6 | 79 | 44.0 | 77.8 | 42.9 | 44.8 | 38.0 | 52.5 |
| ✓ | ✓ | ✓ | 3.76 M | 8.9 | 69 | **45.2** | **78.5** | **48.0** | 44.1 | **39.2** | 53.5 |

- 三个模块单独加入时，AP<sub>50</sub> 都提升 0.8~1.0 个点；三者组合时 AP<sub>50</sub> +2.7、AP<sub>75</sub> +2.1，说明检出率和定位精度都有提升。
- CCA 几乎不增加参数，对小目标 AP<sub>S</sub> 的提升最大（+7.7）。
- **代价**：推理速度从 185 FPS 降到 69 FPS，大目标 AP<sub>L</sub> 下降 3.3 个点。

### 与其他检测器对比

| 模型 | 框架 | Params | GFLOPs | AP<sub>50:95</sub> | AP<sub>50</sub> | AP<sub>75</sub> |
|---|---|--:|--:|--:|--:|--:|
| Faster R-CNN (R50-FPN) | MMDetection, 24 ep | 41.37 M | 90.9 | 40.9 | **81.0** | 36.6 |
| Mask R-CNN (R50-FPN) | MMDetection, 24 ep | 44.00 M | 142.0 | 41.2 | 79.0 | 39.4 |
| SSD512 (VGG16) | MMDetection, 24 ep | 25.12 M | 88.2 | 36.5 | 77.4 | 29.8 |
| TOOD (R50-FPN) | MMDetection, 24 ep | 32.03 M | 78.9 | 39.4 | 74.7 | 34.8 |
| YOLOv8n | ultralytics, 150 ep | 3.01 M | 8.1 | 44.2 | 75.8 | 45.9 |
| **Ours** | ultralytics, 150 ep | 3.76 M | 8.9 | **45.2** | 78.5 | **48.0** |

本文模型的 AP<sub>50:95</sub> 和 AP<sub>75</sub> 最高，参数量约为两阶段检测器的 1/11；AP<sub>50</sub> 低于 Faster R-CNN 和 Mask R-CNN。对比模型的数字取自 [results/baselines/](results/baselines/) 中各自训练日志的最后一轮（bbox 指标）。

### 可视化

| Grad-CAM 热力图（上：YOLOv8n，下：本文） | mAP@0.5 训练曲线 |
|:-:|:-:|
| ![heatmap](results/figures/heatmap_compare.jpg) | ![map50](results/figures/map50_curve.jpg) |

更多图表（loss 曲线、PR 曲线、混淆矩阵、逐类结果）见 [docs/05_实验与结果.md](docs/05_实验与结果.md)。

## 快速开始

### 1. 安装

```bash
conda create -n steeldet python=3.10 -y && conda activate steeldet
```
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118   # 按你的 CUDA 版本选择
```
```bash
pip install -r requirements.txt
```

### 2. 用训练好的权重推理（不需要数据集）

```bash
python tools/predict.py --weights weights/yolov8n-CCA-AIFI-CARAFE.pt --source data/samples
```

结果保存在 `runs/predict/`。也可以在自己的代码中使用：

```python
import steeldet                      # 注册 CCA / C2f_CCA / CARAFE
from ultralytics import YOLO

model = YOLO("weights/yolov8n-CCA-AIFI-CARAFE.pt")
results = model("data/samples/scratches_21.jpg")
```

### 3. 准备数据集

下载 NEU-DET（东北大学宋克臣老师课题组发布，也可在 Kaggle 搜索 "NEU surface defect database" 获取），解压后得到 `Annotations/`（VOC XML）和 `JPEGImages/`，然后运行：

```bash
python tools/prepare_data.py --src /path/to/NEU-DET --dst datasets/NEU-DET
```

脚本按 [data/splits/](data/splits/) 中固定的划分生成 YOLO 和 COCO 两种格式的数据。详见 [docs/03_数据集.md](docs/03_数据集.md)。

### 4. 训练、评估、测速

```bash
python tools/train.py --cfg configs/models/yolov8n-CCA-AIFI-CARAFE.yaml --device 0
```
```bash
python tools/val.py --weights runs/train/yolov8n-CCA-AIFI-CARAFE/weights/best.pt --coco
```
```bash
python tools/benchmark.py configs/models/*.yaml --device 0
```

一次跑完全部 8 组消融实验：

```bash
bash scripts/run_ablation.sh
```

### 5. 可视化

```bash
python tools/heatmap.py --weights weights/yolov8n-CCA-AIFI-CARAFE.pt --image data/samples/patches_14.jpg --layer 15
```
```bash
python tools/plot_curves.py results/ablation/yolov8n results/ablation/yolov8n-CCA-AIFI-CARAFE --labels YOLOv8n Ours --out curves.png
```

## 仓库结构

```
steel-defect-yolov8/
├── steeldet/                    改进模块（本项目的核心代码）
│   ├── modules.py               CCA、C2f_CCA、CARAFE 的实现
│   ├── register.py              把自定义模块注册进官方 ultralytics
│   └── utils.py                 数据配置路径处理
├── configs/
│   ├── models/                  8 个模型结构 YAML（基线 + 6 个消融 + 最终模型）
│   └── data/neu-det.yaml        数据集配置
├── tools/
│   ├── prepare_data.py          VOC XML → YOLO TXT + COCO JSON，按固定划分生成数据集
│   ├── train.py                 训练
│   ├── val.py                   评估（ultralytics 指标 + COCO 指标）
│   ├── predict.py               推理并保存可视化结果
│   ├── benchmark.py             参数量 / GFLOPs / FPS
│   ├── heatmap.py               Grad-CAM 热力图
│   └── plot_curves.py           多组实验的训练曲线对比
├── scripts/run_ablation.sh      一键运行 8 组消融实验
├── data/
│   ├── splits/                  train / val / test 文件名列表（1260 / 360 / 180）
│   └── samples/                 每类 1 张测试图，用于快速试跑
├── weights/                     训练好的权重：基线 yolov8n.pt、最终模型
├── results/
│   ├── ablation/<配置名>/       每组消融实验的 args.yaml、results.csv、验证日志、PR 曲线、混淆矩阵
│   ├── baselines/<模型名>/      对比模型的 MMDetection 配置和训练日志
│   └── figures/                 README 和论文用到的图
└── docs/                        详细文档（见下）
```

## 文档

| 文档 | 内容 |
|---|---|
| [01_项目历程.md](docs/01_项目历程.md) | 这个项目如何从 0 做到完成：每个阶段做了什么、用了什么、产出了什么 |
| [02_技能清单.md](docs/02_技能清单.md) | 完成本项目需要的编程语言、框架、软件、理论知识 |
| [03_数据集.md](docs/03_数据集.md) | NEU-DET 介绍、标注格式转换、数据划分、精确复现须知 |
| [04_模型改进原理.md](docs/04_模型改进原理.md) | YOLOv8n 结构，CCA / AIFI / CARAFE 的原理与代码讲解，逐层尺寸表 |
| [05_实验与结果.md](docs/05_实验与结果.md) | 实验设置、指标含义、完整结果、复现验证、已知局限 |

## 致谢与许可

- 检测框架：[Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)（AGPL-3.0）
- AIFI 出自 RT-DETR：Zhao et al., *DETRs Beat YOLOs on Real-time Object Detection*, CVPR 2024
- CARAFE：Wang et al., *CARAFE: Content-Aware ReAssembly of FEatures*, ICCV 2019
- CCA 结合了 SE（Hu et al., CVPR 2018）、CBAM（Woo et al., ECCV 2018）和 Coordinate Attention（Hou et al., CVPR 2021）的思想
- 数据集：NEU-DET，He et al., *An End-to-End Steel Surface Defect Detection Approach via Fusing Multiple Hierarchical Features*, IEEE TIM 2020
- 对比模型：[MMDetection](https://github.com/open-mmlab/mmdetection)

本项目基于 ultralytics 开发，按其要求以 [AGPL-3.0](LICENSE) 协议开源。

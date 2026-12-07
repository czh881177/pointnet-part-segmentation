# 点云处理与 PointNet 部件分割（计算机视觉与模式识别 Lab1）

从点云基础处理到基于 PointNet 的三维物体部件语义分割，分两部分递进。

## Part 1 · 点云处理基础（`lab1-part1/`）

在 16 类 ShapeNet 风格点云（飞机、车、椅、灯、手机等）上完成：

- 点云读取与可视化（npz/ply）、按真实颜色渲染
- 体素下采样、统计/半径去噪、滤波
- 输出处理前后对比图与结果点云

## Part 2 · PointNet 飞机部件分割（`lab1-part2/`）

基于 fxia22/pointnet.pytorch（MIT，逐字节保留上游 `model.py`，详见 `UPSTREAM.json`），适配现有 HDF5 飞机数据，完成 4 类部件的逐点语义分割：

- PointNetDenseCls（k=4）：输入 T-Net + 共享 MLP + 全局特征拼接 + 分割头，NLLLoss
- 自写适配：HDF5 读取、单位球中心化、CPU/CUDA 兼容、训练/验证/测试分离、按验证集选模型
- 完整训练、测试与结果可视化脚本

### 实测结果（341 个测试实例，每实例 2,048 点）

| 模型（训练点数/形） | 点准确率 | 实例 mIoU |
|---|---|---|
| classroom（256 点） | 0.8800 | 0.7456 |
| **full（512 点）** | **0.9109** | **0.8257** |

## 说明

- 仓库含代码、报告与 Part 1 小数据；HDF5 数据集（train/val/test 约 60MB）与模型检查点（best.pt）未纳入版本库，可按各部分说明准备。
- 环境：Python 3.11、PyTorch、h5py、NumPy、Matplotlib，CPU 可运行。

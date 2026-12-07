# fxia22 PointNet：飞机部件分割适配版

## 代码来源与范围

`pointnet/model.py` 直接来自 https://github.com/fxia22/pointnet.pytorch ，模型文件逐字节保留，没有缩减通道或改写架构。具体提交号及 SHA256 见 UPSTREAM.json，原 MIT 许可证随包保留。

本目录 train.py、test.py、dataset.py、common.py 是面向现有 HDF5 和实验流程编写的适配代码，并非声称上游原脚本逐行不变。upstream_reference 内保留上游原训练脚本和数据读取器，便于比较，不运行其中脚本。

这是第三方 PyTorch PointNet 实现，不是论文作者的官方 TensorFlow 实现。与旧 week2 自编教学模型的检查点不兼容。本适配版另存到子目录，不替换旧材料。

## 只训练飞机，究竟改什么？

若使用原仓库要求的完整 `.pts/.seg` 数据目录，原脚本已经支持类别筛选：
```
python utils/train_segmentation.py --dataset 原始数据目录 --class_choice Airplane
```
需要先按仓库说明安装包；原脚本硬编码 CUDA，上述命令在没有 GPU 的环境不能直接运行。

原数据目录还需保留 synsetoffset2category.txt、train_test_split 的 JSON 划分，以及飞机目录中的 points/*.pts、points_label/*.seg。类别名区分大小写。

你现有的 data/train.h5、val.h5、test.h5 不符合这个读取格式，因此不能只换 --dataset 路径。

本版本的适配包括：
- 读取现有飞机 HDF5，不要求转换为 pts/seg。
- 固定使用 PointNetDenseCls(k=4)。k 是部件类别数，飞机只有一种物体类别不意味着 k=1。
- 标签已经是 0..3，直接用于 NLLLoss，删除原脚本针对 1-based 标签的减 1 操作。
- 使用 CPU/CUDA 明确设备选择，不再强制依赖 GPU。
- 分开 train、val、test，按完整验证循环选择 best.pt，不用 test 在训练过程中选模型。
- 按实际评估点数计算准确率，不保留原脚本写死的 batchSize*2500 分母。
- 调度器在 optimizer 更新后按轮推进，验证使用 eval 和 no_grad。
- 提供独立测试与静态报告图导出。

## T-Net 与网络

使用上游 PointNetDenseCls：输入 3×N，共享层 3→64→128→1024；最大池化得到 1024 维全局特征，与每点 64 维特征拼接为 1088；分割层 1088→512→256→128→4。

输入 3×3 T-Net 始终开启。默认不开启 64×64 特征 T-Net；训练命令加入 --feature-transform 才开启，同时加入上游特征变换正则。

输入为 (B,3,N)，输出为 (B,N,4) 的 log_softmax；适配驱动使用 NLLLoss。与旧教学版输出布局不同。

## 数据

沿用现有飞机数据：train=1958，val=391，test=341，每个原始实例 2048 点。data 是 XYZ，seg 是逐点 0..3 标签，label=0 是飞机物体类别。模型不使用现成真值颜色作为输入。

读取器在完整物体上中心化并缩放到单位球，再同步采样点与标签。训练时使用随机无放回采样及轻微缩放/平移；验证和测试固定采样。这些预处理设置与上游原读取器不完全相同，不宣称重现其论文指标。

## 使用命令

环境建议 Python 3.11、兼容的 PyTorch 2.2+、NumPy、h5py、Matplotlib。Kaggle 可优先使用已有 PyTorch。核心训练不需要 Open3D、plyfile、CUDA 扩展或上游 C++ 可视化组件。

从本目录运行。默认使用本目录 data；也可 --data 指定现有 week2/data 的绝对路径。

先检查流程，以下命令尚未实际执行：
```
python train.py --device cpu --train-limit 100 --val-limit 50 --num-points 128 --epochs 3 --out checkpoints_check
python test.py --device cpu --checkpoint checkpoints_check/best.pt --out test_results_check
python plot_results.py --train-dir checkpoints_check --test-dir test_results_check
```

Kaggle GPU 上训练全部飞机的起始设置：
```
python train.py --device cuda --train-limit 0 --val-limit 0 --num-points 1024 --batch-size 16 --epochs 50 --patience 15 --out checkpoints_airplane
python test.py --device cuda --checkpoint checkpoints_airplane/best.pt --out test_results_airplane
python plot_results.py --train-dir checkpoints_airplane --test-dir test_results_airplane
```

需要特征 T-Net 时，在训练命令加入 --feature-transform，测试自动按检查点配置创建模型。重复实验必须换 --out，以免覆盖已有 best.pt。

50 轮是起始预算，不能保证收敛。检查验证 mIoU 和曲线后再决定是否增加至 100 轮，禁止用测试结果选择轮数。上游完整通道和输入 T-Net 比旧 compact 模型更耗 CPU，不能假定适合两小时机房实验。

上传 Kaggle 时上传此目录并在 /kaggle/working 的可写目录运行，输出也写到该目录。使用静态图，不加 --show。当前无需外部预训练权重。

输出 best.pt 是包含 state_dict 与配置的本适配版检查点，协议为 fxia22_airplane_v1。上游纯 state_dict 或旧教学版权重不能直接替代；即使模型结构可匹配，也要明确其标签、特征 T-Net 和预处理配置。

## 验证范围

本次只下载与核对上游源文件、检查本地 HDF5 文件，并对所有 Python 文件作 AST/编译静态检查。未安装或导入 PyTorch，未运行训练、推理、GPU 或绘图，不提供虚构运行结果。Notebook 和原实验要求尚未切换到此版本。

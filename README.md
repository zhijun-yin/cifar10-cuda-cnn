# CIFAR-10 图像分类

在 CIFAR-10 上实现 PyTorch LeNet 基线与单卡 CUDA CNN。Task 2 使用自写 CUDA 卷积前后向、GPU 数据增强和批归一化，使用 pybind11 连接 Python，并在 Python 中管理计算图与 AdamW。

| 实验 | 官方测试集准确率 |
| --- | ---: |
| Task 1 · LeNet，30 轮 | 68.24% |
| Task 2 · 单视图 | 89.26% |
| Task 2 · 六视图 | 90.50% |

Task 2 有 365,194 个可训练参数，单视图约 17.97 M 次乘加。对相同模型和 45,000 张图做三对测速，把数据增强移到 CUDA 后，单轮中位耗时从 5.89 秒降至 4.03 秒（RTX 5060 Laptop GPU，批量 192）。

## Task 1

在 `Task1` 目录使用 Python 3.11 和 CUDA 版 PyTorch。以下命令按 CUDA 12.8 环境举例。

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python train.py --data-dir ../data --download --epochs 30 --momentum 0
```

[Task 1 实验报告](Task1/report.pdf)

## Task 2

在 `Task2` 目录使用 Python 3.11、CUDA Toolkit 和 Visual Studio C++ Build Tools。将 [CIFAR-10 Python 版](https://www.cs.toronto.edu/~kriz/cifar.html) 解压到仓库根目录的 `data`。实测的 RTX 5060 Laptop GPU 使用 `-Arch 120`，其他 GPU 按实际计算能力选择。

```powershell
python -m pip install -r requirements.txt
powershell -ExecutionPolicy Bypass -File .\build.ps1 -Arch 120
python verify.py
python benchmark.py --data-dir ../data
python train.py --data-dir ../data --out stage1 --skip-test
python train.py --data-dir ../data --out stage2 --init stage1/best_model.npz `
  --epochs 24 --lr 0.00045 --ema-decay 0.92 --all-training-data
```

训练权重保存为 `stage2/best_model.npz`。评估时 `--views 1` 使用单张原图，`--views 6` 使用原图、平移和对应镜像。

```powershell
python train.py --data-dir ../data --evaluate stage2/best_model.npz --views 6
```

[Task 2 实验报告](Task2/report.pdf)

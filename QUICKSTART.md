# Edge-HMCV 快速开始指南

本文档将帮助您在5分钟内快速上手Edge-HMCV系统。

## 安装步骤

### 1. 环境准备

```bash
# 克隆项目
git clone https://github.com/your-repo/edge-hmcv.git
cd edge-hmcv

# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

### 2. 验证安装

```bash
# 运行系统测试
python test_system.py

# 测试命令行工具
python main.py --help
```

## 快速测试

### 1. 使用示例数据推理

```bash
# 下载示例数据（如果还没下载）
# wget https://example.com/edge-hmcv-sample-data.zip
# unzip edge-hmcv-sample-data.zip

# 运行推理
python main.py infer \
    --model_path ./models/edge_hmcv_sola.pth \
    --input ./data/sample \
    --output ./results
```

### 2. 查看结果

```bash
# 查看推理结果
cat ./results/inference_results.json

# 查看可视化结果
ls ./results/visualizations/
```

## 基本用法

### 训练模型

```bash
# Sola少样本训练
python main.py train \
    --config configs/train_sola.yaml \
    --dataset_path ./data/WildBio-MMD

# 普通训练
python main.py train \
    --sola false \
    --epochs 50 \
    --batch_size 32
```

### 推理

```bash
# 单张图像
python main.py infer \
    --input ./data/sample/test_image.jpg \
    --output ./results

# 批量推理
python main.py infer \
    --input ./data/test \
    --batch_size 16 \
    --output ./results

# 实时推理（摄像头）
python main.py infer \
    --input 0 \
    --realtime \
    --output ./results
```

### 部署

```bash
# 树莓派4B部署
python main.py deploy --device raspberrypi4b --build

# Jetson Nano部署
python main.py deploy --device jetson_nano --build

# STM32H743部署
python main.py deploy --device stm32h743
```

## 常见问题

### Q: 如何使用自己的数据集？
A: 将数据集按以下结构组织：
```
your_dataset/
├── train/
│   ├── species_001/
│   │   ├── rgb/
│   │   ├── thermal/
│   │   └── audio/
│   └── ...
└── val/
```

### Q: 如何调整模型参数？
A: 编辑配置文件 `configs/train_sola.yaml` 或使用命令行参数。

### Q: 推理速度太慢怎么办？
A: 启用Edge-DEM模块或使用低功耗模式：
```bash
python main.py infer --inference_mode low_power
```

### Q: 如何查看训练曲线？
A: 训练完成后，可视化结果保存在 `results/visualizations/training_curves.png`

## 下一步

- 阅读 [README.md](README.md) 了解完整功能
- 查看 [configs/](configs/) 目录中的配置文件
- 运行 `test_system.py` 了解各个模块

## 获取帮助

- 提交Issue: https://github.com/your-repo/edge-hmcv/issues
- 邮件: your.email@example.com

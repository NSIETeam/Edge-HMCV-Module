#!/usr/bin/env python3
"""
Edge-HMCV 多模态生物体识别系统 - 主入口文件
支持命令行一键训练/推理/部署
"""

import click
import yaml
import os
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.train.sola_trainer import SolaTrainer
from src.infer.edge_inferencer import EdgeInferencer
from src.deploy.edge_deployer import EdgeDeployer


def load_config(config_path):
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


@click.group()
def cli():
    """Edge-HMCV 多模态生物体识别系统
    
    支持三种核心命令：
    - train: Sola少样本训练
    - infer: 边缘设备推理
    - deploy: 多端部署（Docker/STM32/Jetson）
    """
    pass


@cli.command()
@click.option('--config', default='configs/train_sola.yaml', help='训练配置文件路径')
@click.option('--dataset_path', default='./data/WildBio-MMD', help='数据集路径')
@click.option('--output_dir', default='./models', help='模型输出目录')
@click.option('--resume', is_flag=True, help='是否断点续训')
def train(config, dataset_path, output_dir, resume):
    """Sola少样本训练
    
    基于元学习的少样本训练策略，支持：
    - 骨干网络冻结，仅训练分类/聚类头
    - 轻量化正则化（Dropout=0.05）
    - 自适应学习率调整
    - 断点续训和日志保存
    """
    click.echo("=" * 80)
    click.echo("Edge-HMCV Sola少样本训练启动")
    click.echo("=" * 80)
    
    # 加载配置
    cfg = load_config(config)
    cfg['dataset_path'] = dataset_path
    cfg['output_dir'] = output_dir
    cfg['resume'] = resume
    
    click.echo(f"\n配置文件: {config}")
    click.echo(f"数据集路径: {dataset_path}")
    click.echo(f"输出目录: {output_dir}")
    click.echo(f"断点续训: {resume}")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        # 初始化训练器
        trainer = SolaTrainer(cfg)
        
        # 执行训练
        click.echo("\n开始训练...")
        trainer.train()
        
        # 训练完成
        click.echo("\n" + "=" * 80)
        click.echo("训练完成！模型已保存到: " + output_dir)
        click.echo("=" * 80)
        
    except Exception as e:
        click.echo(f"\n❌ 训练失败: {str(e)}", err=True)
        sys.exit(1)


@cli.command()
@click.option('--model_path', required=True, help='模型文件路径（.pth或.onnx）')
@click.option('--input', required=True, help='输入数据路径（图像/音频文件夹或单个文件）')
@click.option('--output', default='./results', help='推理结果输出目录')
@click.option('--device_type', default='auto', type=click.Choice(['auto', 'high_perf', 'low_power']), help='运行模式')
@click.option('--visualize', is_flag=True, help='是否可视化结果')
def infer(model_path, input, output, device_type, visualize):
    """边缘设备推理
    
    支持多模态输入处理：
    - 可见光RGB：CLAHE/Canny/MSRCR三视角增强
    - 热成像：CLAHE/Sobel/Gamma三视角增强
    - 环境音频：STFT/MFCC/维纳滤波三视角处理
    
    输出：
    - 物种识别结果+置信度
    - 各模态/视角置信度
    - 运行模式（高性能/低功耗）
    - 推理延迟+FPS
    """
    click.echo("=" * 80)
    click.echo("Edge-HMCV 边缘推理启动")
    click.echo("=" * 80)
    
    click.echo(f"\n模型路径: {model_path}")
    click.echo(f"输入路径: {input}")
    click.echo(f"输出目录: {output}")
    click.echo(f"运行模式: {device_type}")
    click.echo(f"可视化: {visualize}")
    
    # 创建输出目录
    os.makedirs(output, exist_ok=True)
    
    try:
        # 初始化推理器
        inferencer = EdgeInferencer(
            model_path=model_path,
            device_type=device_type
        )
        
        # 执行推理
        click.echo("\n开始推理...")
        results = inferencer.infer(input, output, visualize=visualize)
        
        # 输出统计信息
        click.echo("\n" + "=" * 80)
        click.echo("推理完成！")
        click.echo(f"处理样本数: {len(results)}")
        click.echo(f"平均延迟: {inferencer.avg_latency:.2f}ms")
        click.echo(f"平均FPS: {inferencer.avg_fps:.1f}")
        click.echo(f"运行模式: {inferencer.current_mode}")
        click.echo(f"结果已保存到: {output}")
        click.echo("=" * 80)
        
    except Exception as e:
        click.echo(f"\n❌ 推理失败: {str(e)}", err=True)
        sys.exit(1)


@cli.command()
@click.option('--build', is_flag=True, help='是否构建Docker镜像')
@click.option('--device', default='raspberrypi4b', type=click.Choice(['raspberrypi4b', 'jetson_nano', 'stm32h743']), help='目标设备')
@click.option('--output_dir', default='./deploy', help='部署输出目录')
def deploy(build, device, output_dir):
    """边缘设备多端部署
    
    支持三类边缘设备：
    - STM32H743（MCU）：TFLite Micro框架、C++移植
    - 树莓派4B（中端）：TensorRT框架
    - Jetson Nano（高端）：ONNX Runtime框架
    
    功能：
    - 生成Docker镜像
    - 输出边缘设备运行命令
    - 模型转换步骤（PyTorch→ONNX→TFLite/TensorRT）
    - 部署报告（能耗/延迟/FPS）
    """
    click.echo("=" * 80)
    click.echo("Edge-HMCV 边缘部署启动")
    click.echo("=" * 80)
    
    click.echo(f"\n目标设备: {device}")
    click.echo(f"输出目录: {output_dir}")
    click.echo(f"构建Docker: {build}")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        # 初始化部署器
        deployer = EdgeDeployer(
            device_type=device,
            output_dir=output_dir
        )
        
        # 执行部署
        click.echo("\n开始部署...")
        deployer.deploy(build_docker=build)
        
        # 输出部署信息
        click.echo("\n" + "=" * 80)
        click.echo("部署完成！")
        click.echo(f"Docker镜像: {deployer.docker_image_name}")
        click.echo(f"部署报告: {deployer.deployment_report}")
        click.echo(f"运行命令已保存到: {output_dir}/")
        click.echo("=" * 80)
        
    except Exception as e:
        click.echo(f"\n❌ 部署失败: {str(e)}", err=True)
        sys.exit(1)


@cli.command()
@click.option('--input', default='./data/sample', help='测试数据路径')
def test(input):
    """快速测试
    
    使用示例测试数据验证系统可用性：
    - 可见光/热成像/音频各10组样本
    - 输出测试结果+置信度
    """
    click.echo("=" * 80)
    click.echo("Edge-HMCV 快速测试")
    click.echo("=" * 80)
    click.echo(f"\n测试数据: {input}")
    
    try:
        # 检查测试数据是否存在
        test_dirs = [
            Path(input) / "rgb",
            Path(input) / "thermal",
            Path(input) / "audio"
        ]
        
        for test_dir in test_dirs:
            if not test_dir.exists():
                click.echo(f"\n❌ 测试数据不存在: {test_dir}")
                click.echo("请先运行 python src/utils/generate_test_data.py 生成测试数据")
                sys.exit(1)
        
        # 使用默认模型或提示用户
        model_path = Path("./models/edge_hmcv_sola.pth")
        if not model_path.exists():
            click.echo(f"\n⚠️  模型不存在: {model_path}")
            click.echo("请先运行训练: python main.py train")
            sys.exit(1)
        
        # 执行推理测试
        inferencer = EdgeInferencer(model_path=str(model_path))
        results = inferencer.infer(input, output_dir="./results/test", visualize=False)
        
        # 输出结果摘要
        click.echo("\n测试结果:")
        for i, result in enumerate(results[:5], 1):  # 只显示前5个
            click.echo(f"  样本{i}: 物种={result['species']}, 置信度={result['confidence']:.3f}")
        
        if len(results) > 5:
            click.echo(f"  ... 还有 {len(results)-5} 个样本")
        
        click.echo("\n✅ 测试通过！")
        
    except Exception as e:
        click.echo(f"\n❌ 测试失败: {str(e)}", err=True)
        sys.exit(1)


if __name__ == '__main__':
    cli()

"""
可视化工具
生成对比图、训练曲线、混淆矩阵等可视化结果
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # 非交互式后端，适用于服务器环境
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json


class Visualizer:
    """可视化工具
    
    支持的可视化类型：
    - 训练曲线（Loss、Accuracy等）
    - 混淆矩阵
    - 对比图（2D vs 3D、有/无DEM、Sola vs 普通训练）
    - 能耗对比图
    - 精度对比图
    - ROC曲线
    - 置信度分布图
    """
    
    def __init__(self, output_dir: str = './results/visualizations'):
        """
        Args:
            output_dir: 可视化输出目录
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 设置绘图风格
        sns.set_style("whitegrid")
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
        plt.rcParams['font.size'] = 10
    
    def plot_training_curves(
        self,
        metrics_history: List[Dict],
        save_name: str = 'training_curves.png'
    ) -> str:
        """绘制训练曲线
        
        Args:
            metrics_history: 训练指标历史列表
            save_name: 保存文件名
        
        Returns:
            str: 保存路径
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Training Curves', fontsize=16, fontweight='bold')
        
        epochs = list(range(1, len(metrics_history) + 1))
        
        # Loss曲线
        if any('loss' in m for m in metrics_history):
            losses = [m['loss'] for m in metrics_history if 'loss' in m]
            axes[0, 0].plot(epochs[:len(losses)], losses, 'b-', linewidth=2, label='Loss')
            axes[0, 0].set_xlabel('Epoch', fontsize=12)
            axes[0, 0].set_ylabel('Loss', fontsize=12)
            axes[0, 0].set_title('Training Loss', fontsize=14)
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
        
        # Accuracy曲线
        if any('accuracy' in m for m in metrics_history):
            accuracies = [m['accuracy'] for m in metrics_history if 'accuracy' in m]
            axes[0, 1].plot(epochs[:len(accuracies)], accuracies, 'g-', linewidth=2, label='Accuracy')
            axes[0, 1].set_xlabel('Epoch', fontsize=12)
            axes[0, 1].set_ylabel('Accuracy', fontsize=12)
            axes[0, 1].set_title('Training Accuracy', fontsize=14)
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)
        
        # F1-score曲线
        if any('f1_macro' in m for m in metrics_history):
            f1_scores = [m['f1_macro'] for m in metrics_history if 'f1_macro' in m]
            axes[1, 0].plot(epochs[:len(f1_scores)], f1_scores, 'r-', linewidth=2, label='F1-macro')
            axes[1, 0].set_xlabel('Epoch', fontsize=12)
            axes[1, 0].set_ylabel('F1-score', fontsize=12)
            axes[1, 0].set_title('F1-score', fontsize=14)
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
        
        # NMI和ARI曲线
        if any('nmi' in m for m in metrics_history):
            nmis = [m['nmi'] for m in metrics_history if 'nmi' in m]
            aris = [m['ari'] for m in metrics_history if 'ari' in m]
            axes[1, 1].plot(epochs[:len(nmis)], nmis, 'c-', linewidth=2, label='NMI')
            axes[1, 1].plot(epochs[:len(aris)], aris, 'm-', linewidth=2, label='ARI')
            axes[1, 1].set_xlabel('Epoch', fontsize=12)
            axes[1, 1].set_ylabel('Score', fontsize=12)
            axes[1, 1].set_title('Clustering Metrics', fontsize=14)
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return str(save_path)
    
    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        class_names: Optional[List[str]] = None,
        save_name: str = 'confusion_matrix.png'
    ) -> str:
        """绘制混淆矩阵
        
        Args:
            y_true: 真实标签
            y_pred: 预测标签
            class_names: 类别名称列表
            save_name: 保存文件名
        
        Returns:
            str: 保存路径
        """
        from sklearn.metrics import confusion_matrix
        
        cm = confusion_matrix(y_true, y_pred)
        
        # 如果类别太多，只显示前20个
        if len(cm) > 20:
            cm = cm[:20, :20]
            if class_names:
                class_names = class_names[:20]
        
        plt.figure(figsize=(12, 10))
        
        # 归一化
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        # 绘制
        sns.heatmap(
            cm_normalized,
            annot=True,
            fmt='.2f',
            cmap='Blues',
            xticklabels=class_names if class_names else range(len(cm)),
            yticklabels=class_names if class_names else range(len(cm)),
            cbar_kws={'label': 'Normalized Count'}
        )
        
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return str(save_path)
    
    def plot_2d_vs_3d_comparison(
        self,
        acc_2d: float,
        acc_3d: float,
        f1_2d: float,
        f1_3d: float,
        save_name: str = '2d_vs_3d_comparison.png'
    ) -> str:
        """绘制2D vs 3D识别效果对比图
        
        Args:
            acc_2d: 2D识别准确率
            acc_3d: 3D+2D融合识别准确率
            f1_2d: 2D识别F1-score
            f1_3d: 3D+2D融合识别F1-score
        
        Returns:
            str: 保存路径
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle('2D vs 3D+2D Recognition Comparison', 
                     fontsize=16, fontweight='bold')
        
        # Accuracy对比
        methods = ['2D Only', '3D+2D Fusion']
        accuracies = [acc_2d, acc_3d]
        colors = ['#3498db', '#e74c3c']
        
        bars = ax1.bar(methods, accuracies, color=colors, alpha=0.7, edgecolor='black')
        ax1.set_ylabel('Accuracy', fontsize=12)
        ax1.set_title('Accuracy Comparison', fontsize=14)
        ax1.set_ylim([0, 1.0])
        ax1.grid(True, alpha=0.3, axis='y')
        
        # 在柱子上添加数值
        for bar, acc in zip(bars, accuracies):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{acc:.3f}',
                    ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        # F1-score对比
        f1_scores = [f1_2d, f1_3d]
        bars = ax2.bar(methods, f1_scores, color=colors, alpha=0.7, edgecolor='black')
        ax2.set_ylabel('F1-score', fontsize=12)
        ax2.set_title('F1-score Comparison', fontsize=14)
        ax2.set_ylim([0, 1.0])
        ax2.grid(True, alpha=0.3, axis='y')
        
        for bar, f1 in zip(bars, f1_scores):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{f1:.3f}',
                    ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        plt.tight_layout()
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return str(save_path)
    
    def plot_dem_energy_comparison(
        self,
        energy_without_dem: float,
        energy_with_dem: float,
        fps_without_dem: float,
        fps_with_dem: float,
        save_name: str = 'dem_energy_comparison.png'
    ) -> str:
        """绘制有/无Edge-DEM的能耗对比图
        
        Args:
            energy_without_dem: 无DEM的平均功耗(W)
            energy_with_dem: 有DEM的平均功耗(W)
            fps_without_dem: 无DEM的FPS
            fps_with_dem: 有DEM的FPS
        
        Returns:
            str: 保存路径
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle('Edge-DEM Energy Management Effect', 
                     fontsize=16, fontweight='bold')
        
        # 能耗对比
        modes = ['Without DEM', 'With DEM']
        energies = [energy_without_dem, energy_with_dem]
        colors = ['#e74c3c', '#2ecc71']
        
        bars = ax1.bar(modes, energies, color=colors, alpha=0.7, edgecolor='black')
        ax1.set_ylabel('Power Consumption (W)', fontsize=12)
        ax1.set_title('Energy Consumption Comparison', fontsize=14)
        ax1.grid(True, alpha=0.3, axis='y')
        
        for bar, energy in zip(bars, energies):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{energy:.2f}W',
                    ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        # FPS对比
        fps_values = [fps_without_dem, fps_with_dem]
        bars = ax2.bar(modes, fps_values, color=colors, alpha=0.7, edgecolor='black')
        ax2.set_ylabel('FPS', fontsize=12)
        ax2.set_title('FPS Comparison', fontsize=14)
        ax2.grid(True, alpha=0.3, axis='y')
        
        for bar, fps in zip(bars, fps_values):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{fps:.1f}',
                    ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        # 添加节能率标注
        energy_saving = (energy_without_dem - energy_with_dem) / energy_without_dem * 100
        ax1.text(0.5, max(energies) * 0.9,
                f'Energy Saving: {energy_saving:.1f}%',
                ha='center', va='center', fontsize=12,
                bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.3))
        
        plt.tight_layout()
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return str(save_path)
    
    def plot_sola_comparison(
        self,
        acc_sola: float,
        acc_normal: float,
        f1_sola: float,
        f1_normal: float,
        sample_counts: List[int],
        save_name: str = 'sola_comparison.png'
    ) -> str:
        """绘制Sola少样本训练vs普通训练的对比图
        
        Args:
            acc_sola: Sola训练准确率
            acc_normal: 普通训练准确率
            f1_sola: Sola训练F1-score
            f1_normal: 普通训练F1-score
            sample_counts: 每类样本数列表
        
        Returns:
            str: 保存路径
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle('Sola Few-shot Learning vs Normal Training', 
                     fontsize=16, fontweight='bold')
        
        # Accuracy对比
        methods = ['Normal Training', 'Sola Few-shot']
        accuracies = [acc_normal, acc_sola]
        colors = ['#3498db', '#9b59b6']
        
        bars = ax1.bar(methods, accuracies, color=colors, alpha=0.7, edgecolor='black')
        ax1.set_ylabel('Accuracy', fontsize=12)
        ax1.set_title('Accuracy Comparison', fontsize=14)
        ax1.set_ylim([0, 1.0])
        ax1.grid(True, alpha=0.3, axis='y')
        
        for bar, acc in zip(bars, accuracies):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{acc:.3f}',
                    ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        # F1-score对比
        f1_scores = [f1_normal, f1_sola]
        bars = ax2.bar(methods, f1_scores, color=colors, alpha=0.7, edgecolor='black')
        ax2.set_ylabel('F1-score', fontsize=12)
        ax2.set_title('F1-score Comparison', fontsize=14)
        ax2.set_ylim([0, 1.0])
        ax2.grid(True, alpha=0.3, axis='y')
        
        for bar, f1 in zip(bars, f1_scores):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{f1:.3f}',
                    ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        # 添加样本数标注
        avg_samples = np.mean(sample_counts)
        ax1.text(0.5, 0.5,
                f'Avg Samples/Class: {avg_samples:.0f}',
                ha='center', va='center', fontsize=10,
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
        
        plt.tight_layout()
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return str(save_path)
    
    def plot_confidence_distribution(
        self,
        confidences: np.ndarray,
        labels: np.ndarray,
        save_name: str = 'confidence_distribution.png'
    ) -> str:
        """绘制置信度分布图
        
        Args:
            confidences: 置信度数组
            labels: 标签数组（0: 错误, 1: 正确）
        
        Returns:
            str: 保存路径
        """
        plt.figure(figsize=(10, 6))
        
        # 分离正确和错误的置信度
        correct_conf = confidences[labels == 1]
        wrong_conf = confidences[labels == 0]
        
        # 绘制直方图
        plt.hist(correct_conf, bins=50, alpha=0.7, color='green', 
                label='Correct Predictions', density=True)
        plt.hist(wrong_conf, bins=50, alpha=0.7, color='red', 
                label='Wrong Predictions', density=True)
        
        plt.xlabel('Confidence', fontsize=12)
        plt.ylabel('Density', fontsize=12)
        plt.title('Confidence Distribution', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        
        # 添加统计信息
        plt.axvline(np.mean(correct_conf), color='green', linestyle='--', 
                   alpha=0.7, label=f'Mean Correct: {np.mean(correct_conf):.3f}')
        plt.axvline(np.mean(wrong_conf), color='red', linestyle='--', 
                   alpha=0.7, label=f'Mean Wrong: {np.mean(wrong_conf):.3f}')
        
        plt.tight_layout()
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return str(save_path)
    
    def plot_multimodal_performance(
        self,
        modalities: List[str],
        accuracies: List[float],
        save_name: str = 'multimodal_performance.png'
    ) -> str:
        """绘制多模态性能对比图
        
        Args:
            modalities: 模态名称列表
            accuracies: 准确率列表
        
        Returns:
            str: 保存路径
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # 绘制柱状图
        colors = plt.cm.Set3(np.linspace(0, 1, len(modalities)))
        bars = ax.bar(modalities, accuracies, color=colors, alpha=0.7, edgecolor='black')
        
        ax.set_ylabel('Accuracy', fontsize=12)
        ax.set_title('Multimodal Performance Comparison', fontsize=14, fontweight='bold')
        ax.set_ylim([0, 1.0])
        ax.grid(True, alpha=0.3, axis='y')
        
        # 旋转x轴标签
        plt.xticks(rotation=45, ha='right')
        
        # 在柱子上添加数值
        for bar, acc in zip(bars, accuracies):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{acc:.3f}',
                    ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return str(save_path)
    
    def plot_energy_fps_curve(
        self,
        energy_modes: List[str],
        energy_values: List[float],
        fps_values: List[float],
        save_name: str = 'energy_fps_curve.png'
    ) -> str:
        """绘制能耗-FPS曲线
        
        Args:
            energy_modes: 能耗模式列表
            energy_values: 能耗值列表
            fps_values: FPS值列表
        
        Returns:
            str: 保存路径
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # 绘制散点图
        scatter = ax.scatter(energy_values, fps_values, 
                            c=range(len(energy_modes)), 
                            s=200, alpha=0.7, 
                            cmap='viridis',
                            edgecolor='black')
        
        # 添加标签
        for i, mode in enumerate(energy_modes):
            ax.annotate(mode, 
                       (energy_values[i], fps_values[i]),
                       xytext=(5, 5), textcoords='offset points',
                       fontsize=9)
        
        ax.set_xlabel('Power Consumption (W)', fontsize=12)
        ax.set_ylabel('FPS', fontsize=12)
        ax.set_title('Energy-FPS Trade-off', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = self.output_dir / save_name
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return str(save_path)
    
    def generate_summary_report(
        self,
        metrics_dict: Dict,
        save_name: str = 'summary_report.html'
    ) -> str:
        """生成HTML格式的总结报告
        
        Args:
            metrics_dict: 指标字典
        
        Returns:
            str: 保存路径
        """
        html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Edge-HMCV Training Report</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; }}
        h1 {{ color: #2c3e50; }}
        h2 {{ color: #34495e; border-bottom: 2px solid #3498db; }}
        table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
        th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
        th {{ background-color: #3498db; color: white; }}
        tr:nth-child(even) {{ background-color: #f2f2f2; }}
        .metric {{ font-weight: bold; }}
        .value {{ color: #e74c3c; }}
    </style>
</head>
<body>
    <h1>Edge-HMCV Training & Evaluation Report</h1>
    <p>Generated on: {np.datetime64('now')}</p>
    
    <h2>Overall Metrics</h2>
    <table>
"""
        
        for key, value in metrics_dict.items():
            if isinstance(value, (int, float)):
                html_content += f"""
        <tr>
            <td class="metric">{key}</td>
            <td class="value">{value:.4f}</td>
        </tr>"""
        
        html_content += """
    </table>
    
    <h2>Visualization Gallery</h2>
    <p>All visualizations are saved in the output directory.</p>
    
</body>
</html>
"""
        
        save_path = self.output_dir / save_name
        with open(save_path, 'w') as f:
            f.write(html_content)
        
        return str(save_path)


def create_all_comparisons(
    metrics_2d: Dict,
    metrics_3d: Dict,
    metrics_with_dem: Dict,
    metrics_without_dem: Dict,
    metrics_sola: Dict,
    metrics_normal: Dict,
    output_dir: str = './results/visualizations'
) -> List[str]:
    """创建所有对比图
    
    Args:
        metrics_2d: 2D识别指标
        metrics_3d: 3D+2D融合识别指标
        metrics_with_dem: 有DEM的指标
        metrics_without_dem: 无DEM的指标
        metrics_sola: Sola训练指标
        metrics_normal: 普通训练指标
        output_dir: 输出目录
    
    Returns:
        list: 生成的图片路径列表
    """
    visualizer = Visualizer(output_dir)
    paths = []
    
    # 2D vs 3D对比
    path = visualizer.plot_2d_vs_3d_comparison(
        acc_2d=metrics_2d.get('accuracy', 0),
        acc_3d=metrics_3d.get('accuracy', 0),
        f1_2d=metrics_2d.get('f1_macro', 0),
        f1_3d=metrics_3d.get('f1_macro', 0)
    )
    paths.append(path)
    
    # DEM能耗对比
    path = visualizer.plot_dem_energy_comparison(
        energy_without_dem=metrics_without_dem.get('avg_power', 0),
        energy_with_dem=metrics_with_dem.get('avg_power', 0),
        fps_without_dem=metrics_without_dem.get('fps', 0),
        fps_with_dem=metrics_with_dem.get('fps', 0)
    )
    paths.append(path)
    
    # Sola对比
    path = visualizer.plot_sola_comparison(
        acc_sola=metrics_sola.get('accuracy', 0),
        acc_normal=metrics_normal.get('accuracy', 0),
        f1_sola=metrics_sola.get('f1_macro', 0),
        f1_normal=metrics_normal.get('f1_macro', 0),
        sample_counts=metrics_sola.get('sample_counts', [10])
    )
    paths.append(path)
    
    return paths


# 导出
__all__ = ['Visualizer', 'create_all_comparisons']

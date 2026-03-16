"""
指标计算工具
计算ACC、NMI、ARI、F1-score等评估指标
"""

import numpy as np
from typing import List, Dict, Optional
from sklearn.metrics import (
    accuracy_score,
    normalized_mutual_info_score,
    adjusted_rand_score,
    f1_score,
    confusion_matrix
)


class MetricsCalculator:
    """指标计算器
    
    计算常用的分类和聚类指标：
    - ACC（准确率）
    - NMI（标准化互信息）
    - ARI（调整兰德指数）
    - F1-score（宏平均/微平均）
    """
    
    def __init__(self):
        self.metrics_history = []
    
    def calculate(
        self,
        predictions: List[int],
        labels: List[int],
        loss: Optional[float] = None
    ) -> Dict[str, float]:
        """计算所有指标
        
        Args:
            predictions: 预测标签列表
            labels: 真实标签列表
            loss: 损失值（可选）
        
        Returns:
            dict: 指标字典
        """
        metrics = {}
        
        # 基础指标
        metrics['accuracy'] = accuracy_score(labels, predictions)
        metrics['nmi'] = normalized_mutual_info_score(labels, predictions)
        metrics['ari'] = adjusted_rand_score(labels, predictions)
        
        # F1-score
        metrics['f1_macro'] = f1_score(labels, predictions, average='macro', zero_division=0)
        metrics['f1_micro'] = f1_score(labels, predictions, average='micro', zero_division=0)
        metrics['f1_weighted'] = f1_score(labels, predictions, average='weighted', zero_division=0)
        
        # 每个类别的F1-score
        class_f1 = f1_score(labels, predictions, average=None, zero_division=0)
        metrics['f1_per_class'] = class_f1.tolist()
        
        # 混淆矩阵
        conf_mat = confusion_matrix(labels, predictions)
        metrics['confusion_matrix'] = conf_mat.tolist()
        
        # 损失
        if loss is not None:
            metrics['loss'] = loss
        
        # 保存历史
        self.metrics_history.append(metrics)
        
        return metrics
    
    def calculate_clustering_metrics(
        self,
        cluster_labels: List[int],
        true_labels: List[int]
    ) -> Dict[str, float]:
        """计算聚类专用指标
        
        Args:
            cluster_labels: 聚类标签
            true_labels: 真实标签
        
        Returns:
            dict: 聚类指标字典
        """
        metrics = {}
        
        # 标准化互信息
        metrics['nmi'] = normalized_mutual_info_score(true_labels, cluster_labels)
        
        # 调整兰德指数
        metrics['ari'] = adjusted_rand_score(true_labels, cluster_labels)
        
        # 轮廓系数
        from sklearn.metrics import silhouette_score
        if len(set(cluster_labels)) > 1:
            metrics['silhouette_score'] = silhouette_score(
                np.array(cluster_labels).reshape(-1, 1),
                cluster_labels
            )
        else:
            metrics['silhouette_score'] = 0.0
        
        return metrics
    
    def calculate_per_class_metrics(
        self,
        predictions: List[int],
        labels: List[int],
        num_classes: int
    ) -> Dict[str, List[float]]:
        """计算每个类别的详细指标
        
        Args:
            predictions: 预测标签
            labels: 真实标签
            num_classes: 类别数量
        
        Returns:
            dict: 每个类别的指标
        """
        from sklearn.metrics import precision_recall_fscore_support
        
        precision, recall, f1, support = precision_recall_fscore_support(
            labels, predictions, average=None, zero_division=0
        )
        
        return {
            'precision': precision.tolist(),
            'recall': recall.tolist(),
            'f1': f1.tolist(),
            'support': support.tolist()
        }
    
    def calculate_top_k_accuracy(
        self,
        predictions: np.ndarray,
        labels: np.ndarray,
        k: int = 5
    ) -> float:
        """计算Top-K准确率
        
        Args:
            predictions: 预测概率 [N, num_classes]
            labels: 真实标签 [N]
            k: Top-K中的K值
        
        Returns:
            float: Top-K准确率
        """
        top_k_preds = np.argsort(predictions, axis=1)[:, -k:]
        correct = 0
        
        for i, label in enumerate(labels):
            if label in top_k_preds[i]:
                correct += 1
        
        return correct / len(labels)
    
    def calculate_calibration(
        self,
        predictions: np.ndarray,
        labels: np.ndarray,
        n_bins: int = 10
    ) -> Dict[str, float]:
        """计算校准指标
        
        Args:
            predictions: 预测概率 [N, num_classes]
            labels: 真实标签 [N]
            n_bins: 分箱数量
        
        Returns:
            dict: 校准指标
        """
        from sklearn.calibration import calibration_curve
        
        # 获取预测概率和正确性
        probs = np.max(predictions, axis=1)
        correct = (predictions.argmax(axis=1) == labels).astype(float)
        
        # 计算校准曲线
        prob_true, prob_pred = calibration_curve(correct, probs, n_bins=n_bins)
        
        # 期望校准误差（ECE）
        ece = 0.0
        for i in range(n_bins):
            if np.sum((probs >= prob_pred[i]) & (probs < prob_pred[i+1] if i < n_bins-1 else True)) > 0:
                ece += np.abs(prob_true[i] - prob_pred[i]) * np.sum(
                    (probs >= prob_pred[i]) & (probs < prob_pred[i+1] if i < n_bins-1 else True)
                )
        
        ece /= len(labels)
        
        return {
            'ece': float(ece),
            'prob_true': prob_true.tolist(),
            'prob_pred': prob_pred.tolist()
        }
    
    def get_average_metrics(self) -> Dict[str, float]:
        """获取历史指标的平均值"""
        if not self.metrics_history:
            return {}
        
        avg_metrics = {}
        for key in self.metrics_history[0].keys():
            if key not in ['f1_per_class', 'confusion_matrix']:
                values = [m[key] for m in self.metrics_history if key in m]
                if values:
                    avg_metrics[f'avg_{key}'] = np.mean(values)
                    avg_metrics[f'std_{key}'] = np.std(values)
        
        return avg_metrics
    
    def print_metrics(self, metrics: Dict[str, float], prefix: str = ""):
        """打印指标
        
        Args:
            metrics: 指标字典
            prefix: 打印前缀
        """
        print(f"\n{prefix}指标:")
        print(f"  Loss: {metrics.get('loss', 0):.4f}")
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  NMI: {metrics['nmi']:.4f}")
        print(f"  ARI: {metrics['ari']:.4f}")
        print(f"  F1-macro: {metrics['f1_macro']:.4f}")
        print(f"  F1-micro: {metrics['f1_micro']:.4f}")
        print(f"  F1-weighted: {metrics['f1_weighted']:.4f}")


def calculate_confidence_metrics(
    confidences: List[float],
    threshold: float = 0.5
) -> Dict[str, float]:
    """计算置信度相关指标
    
    Args:
        confidences: 置信度列表
        threshold: 置信度阈值
    
    Returns:
        dict: 置信度指标
    """
    confidences = np.array(confidences)
    
    return {
        'mean_confidence': float(np.mean(confidences)),
        'std_confidence': float(np.std(confidences)),
        'min_confidence': float(np.min(confidences)),
        'max_confidence': float(np.max(confidences)),
        'median_confidence': float(np.median(confidences)),
        'high_conf_ratio': float(np.sum(confidences > threshold) / len(confidences)),
        'low_conf_ratio': float(np.sum(confidences <= threshold) / len(confidences))
    }


def calculate_latency_metrics(
    latencies: List[float],
    target_fps: float = 30.0
) -> Dict[str, float]:
    """计算延迟相关指标
    
    Args:
        latencies: 延迟列表（ms）
        target_fps: 目标FPS
    
    Returns:
        dict: 延迟指标
    """
    latencies = np.array(latencies)
    fps = 1000.0 / latencies
    
    return {
        'mean_latency_ms': float(np.mean(latencies)),
        'std_latency_ms': float(np.std(latencies)),
        'min_latency_ms': float(np.min(latencies)),
        'max_latency_ms': float(np.max(latencies)),
        'p50_latency_ms': float(np.percentile(latencies, 50)),
        'p95_latency_ms': float(np.percentile(latencies, 95)),
        'p99_latency_ms': float(np.percentile(latencies, 99)),
        'mean_fps': float(np.mean(fps)),
        'target_fps_meet_ratio': float(np.sum(fps >= target_fps) / len(fps))
    }


def calculate_energy_metrics(
    power_modes: List[str],
    power_consumptions: Dict[str, float]
) -> Dict[str, float]:
    """计算能耗相关指标
    
    Args:
        power_modes: 运行模式列表
        power_consumptions: 各模式功耗字典
    
    Returns:
        dict: 能耗指标
    """
    mode_counts = {}
    for mode in power_modes:
        if mode not in mode_counts:
            mode_counts[mode] = 0
        mode_counts[mode] += 1
    
    total_count = len(power_modes)
    
    # 计算平均功耗
    avg_power = 0.0
    for mode, count in mode_counts.items():
        avg_power += count * power_consumptions.get(mode, 1.0)
    avg_power /= total_count
    
    # 计算节能比例
    high_perf_power = power_consumptions.get('high_performance', 2.5)
    energy_saving_ratio = 1.0 - (avg_power / high_perf_power)
    
    return {
        'avg_power_w': float(avg_power),
        'energy_saving_ratio': float(energy_saving_ratio),
        'energy_saving_percent': float(energy_saving_ratio * 100),
        'high_perf_ratio': float(mode_counts.get('high_performance', 0) / total_count),
        'low_power_ratio': float(mode_counts.get('low_power', 0) / total_count),
        'mode_counts': mode_counts
    }

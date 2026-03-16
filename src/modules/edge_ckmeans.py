"""
Edge-CKMeans置信度耦合轻量化聚类模块
改进K-Means++，将模态-视角置信度融入样本分配+中心更新
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import time


class EdgeCKMeans:
    """置信度耦合轻量化聚类（Edge-Confidence-weighted K-Means）
    
    改进K-Means++算法：
    1. 加权距离：d_weight = d / (S + 1e-6)，置信度越高权重越大
    2. 中心更新：仅对高置信度样本(S>0.5)加权平均
    3. 初始化：仅采样10%高置信度样本
    4. 固定迭代20次（低功耗模式可降至5次）
    
    适配边缘设备：内存占用降至最低，中间特征即时释放
    """
    
    def __init__(self, config: Dict):
        """
        Args:
            config: 配置字典
        """
        self.config = config
        clustering_config = config.get('clustering', {})
        
        self.n_clusters = clustering_config.get('num_clusters', 50)  # 50+物种
        self.max_iter = clustering_config.get('max_iterations', 20)  # 固定迭代20次
        self.low_power_max_iter = clustering_config.get('max_iterations', 5)  # 低功耗模式5次
        self.confidence_threshold = clustering_config.get('confidence_threshold', 0.5)  # 高置信度阈值
        self.init_percent = clustering_config.get('init_percent', 0.1)  # 初始化采样10%
        self.random_state = 42
    
    def cluster(
        self,
        features: np.ndarray,
        confidences: Optional[np.ndarray] = None,
        low_power_mode: bool = False,
        verbose: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """置信度耦合聚类
        
        Args:
            features: 特征矩阵 [n_samples, feature_dim]
            confidences: 样本置信度 [n_samples]（可选）
            low_power_mode: 是否低功耗模式
            verbose: 是否输出详细信息
        
        Returns:
            labels: 聚类标签 [n_samples]
            cluster_confs: 各簇置信度 [n_clusters]
            stats: 聚类统计信息
        """
        start_time = time.time()
        
        # 参数检查
        if len(features.shape) != 2:
            raise ValueError("features应为2D数组 [n_samples, feature_dim]")
        
        n_samples, feature_dim = features.shape
        
        # 如果没有提供置信度，使用默认值
        if confidences is None:
            confidences = np.ones(n_samples) * 0.5
        elif len(confidences) != n_samples:
            raise ValueError("confidences长度应与features样本数一致")
        
        # 确定迭代次数
        max_iter = self.low_power_max_iter if low_power_mode else self.max_iter
        
        # 样本数少于簇数，直接返回每个样本一个簇
        if n_samples < self.n_clusters:
            labels = np.arange(n_samples)
            cluster_confs = confidences.copy()
            stats = {
                'iterations': 0,
                'convergence': True,
                'inertia': 0.0,
                'time': time.time() - start_time
            }
            return labels, cluster_confs, stats
        
        # 改进的KMeans++初始化
        centers = self._kmeans_plus_plus_init(
            features,
            confidences,
            low_power_mode
        )
        
        # 聚类迭代
        labels = np.zeros(n_samples, dtype=np.int32)
        prev_centers = centers.copy()
        
        for iteration in range(max_iter):
            # 1. 样本分配（使用加权距离）
            labels = self._assign_samples_weighted(
                features,
                centers,
                confidences
            )
            
            # 2. 中心更新（仅使用高置信度样本）
            new_centers = self._update_centers_weighted(
                features,
                labels,
                confidences
            )
            
            # 3. 检查收敛
            center_shift = np.linalg.norm(new_centers - prev_centers)
            if center_shift < 1e-4:
                if verbose:
                    print(f"在迭代{iteration+1}次后收敛")
                break
            
            prev_centers = new_centers
            centers = new_centers
            
            if verbose and iteration % 5 == 0:
                print(f"迭代{iteration+1}/{max_iter}, 中心偏移: {center_shift:.6f}")
        
        # 计算各簇的置信度
        cluster_confs = self._calculate_cluster_confidences(
            features,
            labels,
            confidences
        )
        
        # 计算聚类统计信息
        inertia = self._calculate_inertia(features, centers, labels, confidences)
        
        stats = {
            'iterations': iteration + 1,
            'convergence': center_shift < 1e-4,
            'inertia': inertia,
            'time': time.time() - start_time
        }
        
        return labels, cluster_confs, stats
    
    def _kmeans_plus_plus_init(
        self,
        features: np.ndarray,
        confidences: np.ndarray,
        low_power_mode: bool
    ) -> np.ndarray:
        """改进的KMeans++初始化
        
        仅采样高置信度样本进行初始化
        """
        n_samples, feature_dim = features.shape
        centers = np.zeros((self.n_clusters, feature_dim))
        
        # 采样高置信度样本
        if low_power_mode:
            # 低功耗模式：仅采样5%样本
            n_init_samples = max(1, int(n_samples * 0.05))
        else:
            # 正常模式：采样10%高置信度样本
            n_init_samples = max(1, int(n_samples * self.init_percent))
        
        # 选择高置信度样本索引
        high_conf_indices = np.where(confidences >= self.confidence_threshold)[0]
        
        if len(high_conf_indices) >= n_init_samples:
            # 随机选择高置信度样本
            init_indices = np.random.choice(
                high_conf_indices,
                size=n_init_samples,
                replace=False
            )
            init_samples = features[init_indices]
            init_confs = confidences[init_indices]
        else:
            # 高置信度样本不足，使用所有样本
            init_samples = features
            init_confs = confidences
        
        # KMeans++初始化
        # 第一个中心随机选择（倾向于高置信度）
        if len(init_samples) > 0:
            # 根据置信度加权随机选择第一个中心
            probs = init_confs / (np.sum(init_confs) + 1e-8)
            first_idx = np.random.choice(len(init_samples), p=probs)
            centers[0] = init_samples[first_idx]
        else:
            centers[0] = features[np.random.choice(n_samples)]
        
        # 后续中心基于距离加权选择
        for i in range(1, self.n_clusters):
            # 计算到最近中心的距离
            distances = np.full(len(init_samples), np.inf)
            for j in range(i):
                dist = np.linalg.norm(init_samples - centers[j], axis=1)
                distances = np.minimum(distances, distances)
            
            # 加权距离：d_weight = d / (S + 1e-6)
            weighted_distances = distances / (init_confs + 1e-8)
            
            # 选择距离最大的样本作为下一个中心
            if len(init_samples) > 0:
                next_idx = np.argmax(weighted_distances)
                centers[i] = init_samples[next_idx]
            else:
                centers[i] = features[np.random.choice(n_samples)]
        
        return centers
    
    def _assign_samples_weighted(
        self,
        features: np.ndarray,
        centers: np.ndarray,
        confidences: np.ndarray
    ) -> np.ndarray:
        """样本分配（加权距离）
        
        使用加权距离分配样本：d_weight = d / (S + 1e-6)
        """
        n_samples = features.shape[0]
        labels = np.zeros(n_samples, dtype=np.int32)
        
        for i in range(n_samples):
            # 计算到所有中心的距离
            distances = np.linalg.norm(centers - features[i], axis=1)
            
            # 加权距离
            weighted_distances = distances / (confidences[i] + 1e-6)
            
            # 分配到加权距离最小的簇
            labels[i] = np.argmin(weighted_distances)
        
        return labels
    
    def _update_centers_weighted(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        confidences: np.ndarray
    ) -> np.ndarray:
        """中心更新（仅使用高置信度样本）
        
        仅对高置信度样本(S>0.5)加权平均更新中心
        """
        n_clusters = self.n_clusters
        feature_dim = features.shape[1]
        new_centers = np.zeros((n_clusters, feature_dim))
        
        for cluster_id in range(n_clusters):
            # 获取属于该簇的样本
            cluster_mask = labels == cluster_id
            cluster_samples = features[cluster_mask]
            cluster_confs = confidences[cluster_mask]
            
            if np.sum(cluster_mask) == 0:
                # 空簇，保留原中心
                new_centers[cluster_id] = np.zeros(feature_dim)
                continue
            
            # 仅使用高置信度样本
            high_conf_mask = cluster_confs >= self.confidence_threshold
            if np.sum(high_conf_mask) == 0:
                # 没有高置信度样本，使用所有样本
                high_conf_samples = cluster_samples
                high_conf_weights = cluster_confs
            else:
                high_conf_samples = cluster_samples[high_conf_mask]
                high_conf_weights = cluster_confs[high_conf_mask]
            
            # 加权平均更新中心
            if len(high_conf_samples) > 0:
                weights = high_conf_weights / (np.sum(high_conf_weights) + 1e-8)
                new_center = np.average(high_conf_samples, axis=0, weights=weights)
                new_centers[cluster_id] = new_center
        
        return new_centers
    
    def _calculate_cluster_confidences(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        confidences: np.ndarray
    ) -> np.ndarray:
        """计算各簇的置信度"""
        cluster_confs = np.zeros(self.n_clusters)
        
        for cluster_id in range(self.n_clusters):
            cluster_mask = labels == cluster_id
            
            if np.sum(cluster_mask) == 0:
                cluster_confs[cluster_id] = 0.0
                continue
            
            # 簇内样本的加权平均置信度
            cluster_confs[cluster_id] = np.mean(confidences[cluster_mask])
        
        return cluster_confs
    
    def _calculate_inertia(
        self,
        features: np.ndarray,
        centers: np.ndarray,
        labels: np.ndarray,
        confidences: np.ndarray
    ) -> float:
        """计算聚类惯性（加权距离平方和）"""
        inertia = 0.0
        
        for i in range(len(features)):
            cluster_id = labels[i]
            distance = np.linalg.norm(features[i] - centers[cluster_id])
            weighted_distance = distance / (confidences[i] + 1e-6)
            inertia += weighted_distance ** 2
        
        return inertia
    
    def predict(
        self,
        features: np.ndarray,
        centers: np.ndarray,
        confidences: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """预测样本的簇标签
        
        Args:
            features: 特征矩阵 [n_samples, feature_dim]
            centers: 聚类中心 [n_clusters, feature_dim]
            confidences: 样本置信度 [n_samples]（可选）
        
        Returns:
            labels: 聚类标签 [n_samples]
        """
        n_samples = features.shape[0]
        labels = np.zeros(n_samples, dtype=np.int32)
        
        # 如果没有提供置信度，使用默认值
        if confidences is None:
            confidences = np.ones(n_samples) * 0.5
        
        for i in range(n_samples):
            distances = np.linalg.norm(centers - features[i], axis=1)
            weighted_distances = distances / (confidences[i] + 1e-6)
            labels[i] = np.argmin(weighted_distances)
        
        return labels
    
    def fit_predict(
        self,
        features: np.ndarray,
        confidences: Optional[np.ndarray] = None,
        low_power_mode: bool = False,
        verbose: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """训练并预测（便捷方法）
        
        Args:
            features: 特征矩阵
            confidences: 样本置信度
            low_power_mode: 是否低功耗模式
            verbose: 是否输出详细信息
        
        Returns:
            labels: 聚类标签
            centers: 聚类中心
            cluster_confs: 簇置信度
        """
        labels, cluster_confs, stats = self.cluster(
            features, confidences, low_power_mode, verbose
        )
        
        # 重新计算中心（使用最终标签）
        centers = self._update_centers_weighted(
            features, labels, confidences if confidences is not None else np.ones(len(features)) * 0.5
        )
        
        return labels, centers, cluster_confs
    
    def get_cluster_info(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        confidences: np.ndarray
    ) -> Dict:
        """获取聚类统计信息"""
        cluster_info = {}
        
        for cluster_id in range(self.n_clusters):
            cluster_mask = labels == cluster_id
            
            info = {
                'size': int(np.sum(cluster_mask)),
                'mean_confidence': float(np.mean(confidences[cluster_mask])),
                'std_confidence': float(np.std(confidences[cluster_mask])),
                'silhouette_score': self._calculate_silhouette(
                    features, labels, confidences, cluster_id
                )
            }
            
            cluster_info[f'cluster_{cluster_id}'] = info
        
        return cluster_info
    
    def _calculate_silhouette(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        confidences: np.ndarray,
        cluster_id: int
    ) -> float:
        """计算单簇的轮廓系数（简化版）"""
        cluster_mask = labels == cluster_id
        cluster_samples = features[cluster_mask]
        
        if len(cluster_samples) <= 1:
            return 0.0
        
        # 计算簇内平均距离
        intra_distances = []
        for i in range(len(cluster_samples)):
            distances = np.linalg.norm(
                cluster_samples - cluster_samples[i],
                axis=1
            )
            # 排除自身
            distances[i] = np.inf
            intra_distances.append(np.min(distances))
        
        a = np.mean(intra_distances)
        
        # 计算最近簇的平均距离
        inter_distances = []
        for other_cluster_id in range(self.n_clusters):
            if other_cluster_id == cluster_id:
                continue
            
            other_mask = labels == other_cluster_id
            other_samples = features[other_mask]
            
            if len(other_samples) == 0:
                continue
            
            # 计算到最近簇的平均距离
            sample_to_other_distances = []
            for i in range(len(cluster_samples)):
                distances = np.linalg.norm(
                    other_samples - cluster_samples[i],
                    axis=1
                )
                sample_to_other_distances.append(np.mean(distances))
            
            b = np.mean(sample_to_other_distances)
            inter_distances.append(b)
        
        if not inter_distances:
            return 0.0
        
        b = min(inter_distances)
        
        # 轮廓系数
        silhouette = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
        
        return silhouette
    
    def set_params(self, **kwargs):
        """设置聚类参数"""
        if 'n_clusters' in kwargs:
            self.n_clusters = kwargs['n_clusters']
        if 'max_iter' in kwargs:
            self.max_iter = kwargs['max_iter']
        if 'confidence_threshold' in kwargs:
            self.confidence_threshold = kwargs['confidence_threshold']
        if 'init_percent' in kwargs:
            self.init_percent = kwargs['init_percent']
    
    def get_params(self) -> Dict:
        """获取聚类参数"""
        return {
            'n_clusters': self.n_clusters,
            'max_iter': self.max_iter,
            'low_power_max_iter': self.low_power_max_iter,
            'confidence_threshold': self.confidence_threshold,
            'init_percent': self.init_percent
        }

"""
Edge-CAW二级置信度计算与多模态权重融合模块
实现视角置信度、模态置信度计算和动态加权融合
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional


class EdgeCAW:
    """二级置信度计算与多模态权重融合（Edge-Confidence-Aware Weighting）
    
    实现三级置信度体系：
    1. 视角置信度：融合特征范数+聚类中心最大余弦相似度+场景适配系数α_v
    2. 模态置信度：对视角置信度加权平均（自定义视角相关系数w_v，和为1）
    3. 多模态融合：按模态置信度软加权融合，公式：
       F = Σ(S_m / ΣS_i) × F_m
    """
    
    def __init__(self, config: Dict):
        """
        Args:
            config: 配置字典
        """
        self.config = config
        fusion_config = config.get('fusion', {})
        
        # 视角相关系数（和为1）
        self.view_weights = fusion_config.get('view_weights', {
            'rgb': [0.4, 0.3, 0.3],      # 三视角权重
            'thermal': [0.4, 0.3, 0.3],
            'audio': [0.4, 0.3, 0.3]
        })
        
        # 模态基础权重
        self.modal_base_weights = fusion_config.get('modal_weights', {
            'rgb': 0.4,
            'thermal': 0.35,
            'audio': 0.25
        })
    
    def calculate_confidence(
        self,
        data: Dict,
        scene_info: Optional[Dict] = None,
        cluster_centers: Optional[Dict] = None
    ) -> Dict[str, np.ndarray]:
        """计算二级置信度
        
        Args:
            data: 数据字典，包含views（各模态三视角）和features（对齐后特征）
            scene_info: 场景信息（包含α_v）
            cluster_centers: 聚类中心（用于计算余弦相似度）
        
        Returns:
            dict: {
                'view_confidence': 视角置信度字典,
                'modality_confidence': 模态置信度字典,
                'fused_confidence': 融合置信度
            }
        """
        view_confidence = {}
        modality_confidence = {}
        
        # 计算各模态的视角置信度
        if 'views' in data:
            if 'rgb' in data['views']:
                view_confidence['rgb'] = self._calculate_view_confidence(
                    data['views']['rgb'],
                    scene_info,
                    cluster_centers.get('rgb') if cluster_centers else None
                )
            
            if 'thermal' in data['views']:
                view_confidence['thermal'] = self._calculate_view_confidence(
                    data['views']['thermal'],
                    scene_info,
                    cluster_centers.get('thermal') if cluster_centers else None
                )
            
            if 'audio' in data['views']:
                view_confidence['audio'] = self._calculate_view_confidence(
                    data['views']['audio'],
                    scene_info,
                    cluster_centers.get('audio') if cluster_centers else None
                )
        
        # 计算模态置信度
        if 'views' in data:
            for modality in ['rgb', 'thermal', 'audio']:
                if modality in data['views'] and modality in view_confidence:
                    modality_confidence[modality] = self._calculate_modality_confidence(
                        view_confidence[modality],
                        scene_info
                    )
        
        # 计算融合置信度
        fused_confidence = self._calculate_fused_confidence(
            modality_confidence,
            scene_info
        )
        
        return {
            'view_confidence': view_confidence,
            'modality_confidence': modality_confidence,
            'fused_confidence': fused_confidence
        }
    
    def _calculate_view_confidence(
        self,
        view_data: Dict,
        scene_info: Optional[Dict] = None,
        cluster_centers: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """计算视角置信度
        
        融合：
        1. 特征范数
        2. 聚类中心最大余弦相似度
        3. 场景适配系数α_v
        
        Args:
            view_data: 视角数据字典（包含view_0, view_1, view_2）
            scene_info: 场景信息
            cluster_centers: 聚类中心
        
        Returns:
            np.ndarray: 三视角的置信度 [conf_0, conf_1, conf_2]
        """
        confidences = []
        
        # 检查是否有置信度信息（预计算的）
        if 'confidence' in view_data:
            view_confs = view_data['confidence']
            # 获取场景适配系数
            alpha_v = 1.0
            if scene_info is not None:
                # 根据模态类型选择对应的α_v
                modality_type = 'rgb'  # 默认
                if 'rgb' in str(view_data):
                    modality_type = 'rgb'
                elif 'thermal' in str(view_data):
                    modality_type = 'thermal'
                elif 'audio' in str(view_data):
                    modality_type = 'audio'
                
                alpha_v = scene_info.get(f'alpha_{modality_type}', 1.0)
            
            # 对每个视角计算置信度
            for view_key in ['view_0', 'view_1', 'view_2']:
                base_conf = view_confs.get(view_key, 0.5)
                
                # 应用场景适配系数
                conf = base_conf * alpha_v
                confidences.append(np.clip(conf, 0, 1))
            
            return np.array(confidences)
        
        # 如果没有预计算的置信度，基于特征计算
        for view_key in ['view_0', 'view_1', 'view_2']:
            if view_key not in view_data:
                confidences.append(0.5)
                continue
            
            view_feature = view_data[view_key]
            
            # 1. 计算特征范数
            feature_norm = np.linalg.norm(view_feature)
            norm_conf = np.tanh(feature_norm / 10.0)  # 归一化到[0,1]
            
            # 2. 计算与聚类中心的余弦相似度（如果有）
            similarity_conf = 0.5
            if cluster_centers is not None:
                # 计算与最近中心的余弦相似度
                feature_flat = view_feature.flatten()
                feature_flat = feature_flat / (np.linalg.norm(feature_flat) + 1e-8)
                
                similarities = []
                for center in cluster_centers:
                    center_flat = center.flatten()
                    center_flat = center_flat / (np.linalg.norm(center_flat) + 1e-8)
                    sim = np.dot(feature_flat, center_flat)
                    similarities.append(sim)
                
                similarity_conf = max(similarities) if similarities else 0.5
            
            # 3. 融合置信度
            conf = 0.6 * norm_conf + 0.4 * similarity_conf
            
            # 4. 应用场景适配系数（可选）
            if scene_info is not None:
                alpha_v = scene_info.get('alpha_rgb', 1.0)  # 默认使用RGB
                conf *= alpha_v
            
            confidences.append(np.clip(conf, 0, 1))
        
        return np.array(confidences)
    
    def _calculate_modality_confidence(
        self,
        view_confidence: np.ndarray,
        scene_info: Optional[Dict] = None
    ) -> float:
        """计算模态置信度
        
        对视角置信度加权平均：
        S_m = Σ(w_v × S_view) / Σw_v
        
        Args:
            view_confidence: 视角置信度数组 [conf_0, conf_1, conf_2]
            scene_info: 场景信息
        
        Returns:
            float: 模态置信度
        """
        # 默认视角权重
        default_weights = np.array([0.4, 0.3, 0.3])
        
        # 确保权重数量匹配
        if len(default_weights) != len(view_confidence):
            weights = np.ones(len(view_confidence)) / len(view_confidence)
        else:
            weights = default_weights
        
        # 加权平均
        modality_conf = np.sum(weights * view_confidence) / (np.sum(weights) + 1e-8)
        
        # 应用场景修正因子
        if scene_info is not None:
            # 根据场景类型调整置信度
            scene_type = scene_info.get('scene_type', 'unknown')
            
            if scene_type == 'night':
                # 夜间降低RGB、提升热成像
                modality_conf *= 0.8
            elif scene_type == 'noisy':
                # 高噪声降低音频
                modality_conf *= 0.7
            elif scene_type == 'low_temp_diff':
                # 低温差降低热成像
                modality_conf *= 0.7
        
        return np.clip(modality_conf, 0, 1)
    
    def _calculate_fused_confidence(
        self,
        modality_confidence: Dict[str, float],
        scene_info: Optional[Dict] = None
    ) -> float:
        """计算融合置信度
        
        融合各模态置信度
        
        Args:
            modality_confidence: 模态置信度字典
            scene_info: 场景信息
        
        Returns:
            float: 融合置信度
        """
        if not modality_confidence:
            return 0.5
        
        # 获取各模态置信度
        confidences = []
        for modality in ['rgb', 'thermal', 'audio']:
            if modality in modality_confidence:
                confidences.append(modality_confidence[modality])
        
        if not confidences:
            return 0.5
        
        # 加权平均（使用模态基础权重）
        weights = []
        for modality in ['rgb', 'thermal', 'audio']:
            if modality in modality_confidence:
                weights.append(self.modal_base_weights.get(modality, 0.33))
        
        if not weights:
            return 0.5
        
        weights = np.array(weights)
        weights = weights / (np.sum(weights) + 1e-8)
        
        fused_conf = np.sum(np.array(confidences) * weights)
        
        return np.clip(fused_conf, 0, 1)
    
    def fuse_features(
        self,
        features: Dict[str, Optional[np.ndarray]],
        modality_confidence: Dict[str, float],
        scene_info: Optional[Dict] = None
    ) -> np.ndarray:
        """多模态特征融合
        
        按模态置信度软加权融合：
        F = Σ(S_m / ΣS_i) × F_m
        
        Args:
            features: 特征字典 {'rgb': rgb_feature, 'thermal': thermal_feature, 'audio': audio_feature}
            modality_confidence: 模态置信度字典
            scene_info: 场景信息（可选）
        
        Returns:
            np.ndarray: 融合后的特征向量
        """
        # 收集有效模态和特征
        valid_modalities = []
        valid_features = []
        valid_confs = []
        
        for modality in ['rgb', 'thermal', 'audio']:
            if modality in features and features[modality] is not None:
                if modality in modality_confidence:
                    valid_modalities.append(modality)
                    valid_features.append(features[modality])
                    valid_confs.append(modality_confidence[modality])
        
        if not valid_modalities:
            raise ValueError("至少需要一种模态数据")
        
        # 归一化置信度
        confidences = np.array(valid_confs)
        confidences = confidences / (np.sum(confidences) + 1e-8)
        
        # 加权融合特征
        fused_feature = np.zeros_like(valid_features[0])
        for i, feature in enumerate(valid_features):
            fused_feature += feature * confidences[i]
        
        # L2归一化
        fused_feature = self._l2_normalize(fused_feature)
        
        return fused_feature
    
    def _l2_normalize(self, features: np.ndarray) -> np.ndarray:
        """L2归一化"""
        norm = np.linalg.norm(features)
        norm = norm if norm > 1e-8 else 1.0
        return features / norm
    
    def get_fusion_weights(
        self,
        modality_confidence: Dict[str, float]
    ) -> Dict[str, float]:
        """获取融合权重
        
        Args:
            modality_confidence: 模态置信度字典
        
        Returns:
            dict: 融合权重字典
        """
        if not modality_confidence:
            return self.modal_base_weights.copy()
        
        # 归一化置信度
        total_conf = sum(modality_confidence.values())
        if total_conf < 1e-8:
            return self.modal_base_weights.copy()
        
        fusion_weights = {}
        for modality, conf in modality_confidence.items():
            fusion_weights[modality] = conf / total_conf
        
        return fusion_weights


class ConfidenceFusionLayer(nn.Module):
    """置信度加权融合层（PyTorch版本，用于训练）
    """
    
    def __init__(self, feature_dim: int, num_modalities: int = 3):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_modalities = num_modalities
        
        # 可学习的融合权重
        self.fusion_weights = nn.Parameter(torch.ones(num_modalities) / num_modalities)
    
    def forward(
        self,
        features: torch.Tensor,
        confidences: torch.Tensor
    ) -> torch.Tensor:
        """置信度加权融合
        
        Args:
            features: 特征张量 [B, N, D] (B=batch, N=num_modalities, D=feature_dim)
            confidences: 置信度张量 [B, N]
        
        Returns:
            torch.Tensor: 融合后的特征 [B, D]
        """
        # 归一化置信度
        norm_confs = confidences / (torch.sum(confidences, dim=1, keepdim=True) + 1e-8)
        
        # 加权求和
        fused = torch.sum(features * norm_confs.unsqueeze(-1), dim=1)
        
        return fused
    
    def get_fusion_weights(self) -> torch.Tensor:
        """获取融合权重"""
        weights = torch.softmax(self.fusion_weights, dim=0)
        return weights.detach().cpu().numpy()

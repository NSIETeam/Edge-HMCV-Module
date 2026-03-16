"""
Edge-FA异构特征对齐模块
基于线性映射+L2归一化实现异构特征对齐，统一特征空间
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Tuple, Optional


class EdgeFA:
    """异构特征对齐模块（Edge-Feature Alignment）
    
    基于线性映射+L2归一化将异构特征统一映射至64维特征空间：
    - 可见光/热成像：128维 → 64维
    - 音频：13维 → 64维
    
    单帧耗时<3ms，适配边缘设备
    """
    
    def __init__(self, config: Dict):
        """
        Args:
            config: 配置字典
        """
        self.config = config
        self.feature_dim = config.get('model', {}).get('feature_dim', 64)
        self.rgb_feature_dim = 128
        self.thermal_feature_dim = 128
        self.audio_feature_dim = 13
        
        # 初始化线性映射参数（随机初始化，实际应通过学习获得）
        self.rgb_mapping = self._init_mapping(self.rgb_feature_dim, self.feature_dim)
        self.thermal_mapping = self._init_mapping(self.thermal_feature_dim, self.feature_dim)
        self.audio_mapping = self._init_mapping(self.audio_feature_dim, self.feature_dim)
        
        # 可学习版本（用于训练）
        self.learnable_mappings = {
            'rgb': nn.Linear(self.rgb_feature_dim, self.feature_dim),
            'thermal': nn.Linear(self.thermal_feature_dim, self.feature_dim),
            'audio': nn.Linear(self.audio_feature_dim, self.feature_dim)
        }
    
    def _init_mapping(self, input_dim: int, output_dim: int) -> Dict[str, np.ndarray]:
        """初始化线性映射参数"""
        np.random.seed(42)
        weight = np.random.randn(input_dim, output_dim) * np.sqrt(2.0 / input_dim)
        bias = np.random.randn(output_dim) * 0.01
        return {'weight': weight, 'bias': bias}
    
    def align_features(
        self,
        features: Dict[str, Optional[np.ndarray]],
        scene_info: Optional[Dict] = None
    ) -> Dict[str, np.ndarray]:
        """对齐异构特征
        
        Args:
            features: 特征字典 {'rgb': rgb_feature, 'thermal': thermal_feature, 'audio': audio_feature}
            scene_info: 场景信息（可选，用于调整映射权重）
        
        Returns:
            dict: 对齐后的特征 {'rgb': aligned_rgb, 'thermal': aligned_thermal, 'audio': aligned_audio}
        """
        aligned = {}
        
        # 对齐RGB特征
        if features.get('rgb') is not None:
            aligned['rgb'] = self._align_rgb(features['rgb'], scene_info)
        
        # 对齐热成像特征
        if features.get('thermal') is not None:
            aligned['thermal'] = self._align_thermal(features['thermal'], scene_info)
        
        # 对齐音频特征
        if features.get('audio') is not None:
            aligned['audio'] = self._align_audio(features['audio'], scene_info)
        
        return aligned
    
    def _align_rgb(
        self,
        rgb_feature: np.ndarray,
        scene_info: Optional[Dict] = None
    ) -> np.ndarray:
        """对齐RGB特征（128维 → 64维）
        
        Args:
            rgb_feature: RGB特征（128维）
            scene_info: 场景信息（可选）
        
        Returns:
            np.ndarray: 对齐后的64维特征
        """
        # 确保输入维度正确
        if rgb_feature.ndim == 1:
            rgb_feature = rgb_feature.reshape(1, -1)
        
        # 应用线性映射
        aligned = np.dot(rgb_feature, self.rgb_mapping['weight']) + self.rgb_mapping['bias']
        
        # 应用场景自适应调整（可选）
        if scene_info is not None:
            alpha = scene_info.get('alpha_rgb', 1.0)
            # 根据场景调整特征尺度
            aligned = aligned * alpha
        
        # L2归一化
        aligned = self._l2_normalize(aligned)
        
        return aligned.squeeze()
    
    def _align_thermal(
        self,
        thermal_feature: np.ndarray,
        scene_info: Optional[Dict] = None
    ) -> np.ndarray:
        """对齐热成像特征（128维 → 64维）
        
        Args:
            thermal_feature: 热成像特征（128维）
            scene_info: 场景信息（可选）
        
        Returns:
            np.ndarray: 对齐后的64维特征
        """
        # 确保输入维度正确
        if thermal_feature.ndim == 1:
            thermal_feature = thermal_feature.reshape(1, -1)
        
        # 应用线性映射
        aligned = np.dot(thermal_feature, self.thermal_mapping['weight']) + self.thermal_mapping['bias']
        
        # 应用场景自适应调整（可选）
        if scene_info is not None:
            alpha = scene_info.get('alpha_thermal', 1.0)
            aligned = aligned * alpha
        
        # L2归一化
        aligned = self._l2_normalize(aligned)
        
        return aligned.squeeze()
    
    def _align_audio(
        self,
        audio_feature: np.ndarray,
        scene_info: Optional[Dict] = None
    ) -> np.ndarray:
        """对齐音频特征（13维 → 64维）
        
        Args:
            audio_feature: 音频特征（13维）
            scene_info: 场景信息（可选）
        
        Returns:
            np.ndarray: 对齐后的64维特征
        """
        # 确保输入维度正确
        if audio_feature.ndim == 1:
            audio_feature = audio_feature.reshape(1, -1)
        
        # 应用线性映射（13 → 64）
        aligned = np.dot(audio_feature, self.audio_mapping['weight']) + self.audio_mapping['bias']
        
        # 应用场景自适应调整（可选）
        if scene_info is not None:
            alpha = scene_info.get('alpha_audio', 1.0)
            aligned = aligned * alpha
        
        # L2归一化
        aligned = self._l2_normalize(aligned)
        
        return aligned.squeeze()
    
    def _l2_normalize(self, features: np.ndarray) -> np.ndarray:
        """L2归一化
        
        Args:
            features: 特征向量
        
        Returns:
            np.ndarray: L2归一化后的特征
        """
        norm = np.linalg.norm(features, axis=-1, keepdims=True)
        norm = np.where(norm < 1e-8, 1.0, norm)  # 避免除零
        return features / norm
    
    def align_features_torch(
        self,
        features: Dict[str, Optional[torch.Tensor]],
        scene_info: Optional[Dict] = None
    ) -> Dict[str, torch.Tensor]:
        """对齐异构特征（PyTorch版本，用于训练）
        
        Args:
            features: 特征字典
            scene_info: 场景信息（可选）
        
        Returns:
            dict: 对齐后的特征
        """
        aligned = {}
        
        # 对齐RGB特征
        if features.get('rgb') is not None:
            aligned['rgb'] = self._align_rgb_torch(features['rgb'], scene_info)
        
        # 对齐热成像特征
        if features.get('thermal') is not None:
            aligned['thermal'] = self._align_thermal_torch(features['thermal'], scene_info)
        
        # 对齐音频特征
        if features.get('audio') is not None:
            aligned['audio'] = self._align_audio_torch(features['audio'], scene_info)
        
        return aligned
    
    def _align_rgb_torch(
        self,
        rgb_feature: torch.Tensor,
        scene_info: Optional[Dict] = None
    ) -> torch.Tensor:
        """对齐RGB特征（PyTorch版本）"""
        if rgb_feature.dim() == 1:
            rgb_feature = rgb_feature.unsqueeze(0)
        
        # 使用可学习的线性映射
        aligned = self.learnable_mappings['rgb'](rgb_feature)
        
        # 应用场景自适应调整
        if scene_info is not None:
            alpha = scene_info.get('alpha_rgb', 1.0)
            aligned = aligned * alpha
        
        # L2归一化
        norm = torch.norm(aligned, p=2, dim=-1, keepdim=True)
        norm = torch.where(norm < 1e-8, torch.ones_like(norm), norm)
        aligned = aligned / norm
        
        return aligned.squeeze()
    
    def _align_thermal_torch(
        self,
        thermal_feature: torch.Tensor,
        scene_info: Optional[Dict] = None
    ) -> torch.Tensor:
        """对齐热成像特征（PyTorch版本）"""
        if thermal_feature.dim() == 1:
            thermal_feature = thermal_feature.unsqueeze(0)
        
        # 使用可学习的线性映射
        aligned = self.learnable_mappings['thermal'](thermal_feature)
        
        # 应用场景自适应调整
        if scene_info is not None:
            alpha = scene_info.get('alpha_thermal', 1.0)
            aligned = aligned * alpha
        
        # L2归一化
        norm = torch.norm(aligned, p=2, dim=-1, keepdim=True)
        norm = torch.where(norm < 1e-8, torch.ones_like(norm), norm)
        aligned = aligned / norm
        
        return aligned.squeeze()
    
    def _align_audio_torch(
        self,
        audio_feature: torch.Tensor,
        scene_info: Optional[Dict] = None
    ) -> torch.Tensor:
        """对齐音频特征（PyTorch版本）"""
        if audio_feature.dim() == 1:
            audio_feature = audio_feature.unsqueeze(0)
        
        # 使用可学习的线性映射
        aligned = self.learnable_mappings['audio'](audio_feature)
        
        # 应用场景自适应调整
        if scene_info is not None:
            alpha = scene_info.get('alpha_audio', 1.0)
            aligned = aligned * alpha
        
        # L2归一化
        norm = torch.norm(aligned, p=2, dim=-1, keepdim=True)
        norm = torch.where(norm < 1e-8, torch.ones_like(norm), norm)
        aligned = aligned / norm
        
        return aligned.squeeze()
    
    def get_mapping_params(self) -> Dict[str, Dict[str, np.ndarray]]:
        """获取映射参数（用于保存/加载）"""
        return {
            'rgb': self.rgb_mapping.copy(),
            'thermal': self.thermal_mapping.copy(),
            'audio': self.audio_mapping.copy()
        }
    
    def set_mapping_params(self, params: Dict[str, Dict[str, np.ndarray]]):
        """设置映射参数（用于加载）"""
        if 'rgb' in params:
            self.rgb_mapping = params['rgb'].copy()
        if 'thermal' in params:
            self.thermal_mapping = params['thermal'].copy()
        if 'audio' in params:
            self.audio_mapping = params['audio'].copy()
    
    def freeze_mappings(self):
        """冻结可学习的映射参数"""
        for mapping in self.learnable_mappings.values():
            for param in mapping.parameters():
                param.requires_grad = False
    
    def unfreeze_mappings(self):
        """解冻可学习的映射参数"""
        for mapping in self.learnable_mappings.values():
            for param in mapping.parameters():
                param.requires_grad = True

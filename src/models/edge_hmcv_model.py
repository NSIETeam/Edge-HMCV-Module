"""
Edge-HMCV多模态生物体识别模型
完整的多模态输入→场景自适应→多视角增强→特征对齐→置信度计算→动态融合→聚类→能耗管理端到端流程
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional
import time

from .mobilenet_extractor import MobileNetV2Extractor, AudioFeatureExtractor
from ..modules.edge_sad import EdgeSAD
from ..modules.edge_fa import EdgeFA
from ..modules.edge_caw import EdgeCAW
from ..modules.edge_ckmeans import EdgeCKMeans
from ..modules.edge_dem import EdgeDEM


class EdgeHMCVModel(nn.Module):
    """Edge-HMCV多模态生物体识别模型
    
    完整端到端流程：
    1. 多模态输入
    2. Edge-SAD场景自适应判断
    3. 模态内多视角增强
    4. Edge-FA异构特征对齐
    5. Edge-CAW二级置信度计算
    6. 动态加权融合
    7. Edge-CKMeans置信度耦合聚类
    8. Edge-DEM动态能耗管理
    """
    
    def __init__(self, config: Dict):
        super().__init__()
        self.config = config
        model_config = config.get('model', {})
        
        # 1. 特征提取器
        self.rgb_extractor = MobileNetV2Extractor(
            pretrained=model_config.get('pretrained', True),
            output_dim=128,
            freeze_backbone=False  # 训练时可解冻
        )
        
        self.thermal_extractor = MobileNetV2Extractor(
            pretrained=False,  # 热成像不需要ImageNet预训练
            output_dim=128,
            freeze_backbone=False
        )
        
        self.audio_extractor = AudioFeatureExtractor(
            sample_rate=16000,
            n_mfcc=13
        )
        
        # 2. 核心模块
        self.edge_sad = EdgeSAD(config)
        self.edge_fa = EdgeFA(config)
        self.edge_caw = EdgeCAW(config)
        self.edge_ckmeans = EdgeCKMeans(config)
        self.edge_dem = EdgeDEM(config)
        
        # 3. 3D建模与特征融合（可选）
        self.use_3d_modeling = config.get('modeling_3d', {}).get('enable', False)
        if self.use_3d_modeling:
            self._init_3d_modeling()
        
        # 4. 分类/聚类头（用于少样本训练）
        self.feature_dim = model_config.get('feature_dim', 64)
        self.classifier = nn.Sequential(
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.05),
            nn.Linear(256, config.get('sola', {}).get('num_classes', 50))
        )
        
        # 统计信息
        self.stats = {
            'total_inferences': 0,
            'total_time': 0.0,
            'high_perf_count': 0,
            'low_power_count': 0
        }
    
    def _init_3d_modeling(self):
        """初始化3D建模模块"""
        # 简化的3D特征提取（实际应使用多视角SFM或结构光）
        self.pca_3d = nn.Parameter(torch.randn(3, self.feature_dim))
    
    def forward(
        self,
        rgb: Optional[torch.Tensor] = None,
        thermal: Optional[torch.Tensor] = None,
        audio: Optional[torch.Tensor] = None,
        return_intermediates: bool = False,
        force_mode: Optional[str] = None
    ) -> Dict:
        """端到端前向传播
        
        Args:
            rgb: RGB图像 [B, 3, H, W]
            thermal: 热成像 [B, 1, H, W]
            audio: 音频 [B, T]
            return_intermediates: 是否返回中间结果
            force_mode: 强制运行模式
        
        Returns:
            dict: {
                'predictions': 预测结果,
                'confidence': 置信度,
                'power_mode': 运行模式,
                'latency': 推理延迟,
                ...
            }
        """
        start_time = time.time()
        
        # 准备数据字典
        data = {'rgb': rgb, 'thermal': thermal, 'audio': audio}
        
        # 步骤1: 场景自适应判断（Edge-SAD）
        scene_info = self._detect_scene(data)
        
        # 步骤2: 决定运行模式（Edge-DEM）
        if force_mode is not None:
            self.edge_dem.set_mode(force_mode)
        
        power_mode = self.edge_dem.determine_power_mode(
            data, scene_info
        )
        
        # 根据运行模式调整计算
        active_modalities = self.edge_dem.get_active_modalities()
        views_count = self.edge_dem.get_views_count()
        
        # 步骤3: 特征提取
        features = {}
        if 'rgb' in active_modalities and rgb is not None:
            features['rgb'] = self._extract_rgb_features(rgb, views_count)
        
        if 'thermal' in active_modalities and thermal is not None:
            features['thermal'] = self._extract_thermal_features(thermal, views_count)
        
        if 'audio' in active_modalities and audio is not None:
            features['audio'] = self._extract_audio_features(audio, views_count)
        
        # 步骤4: 异构特征对齐（Edge-FA）
        aligned_features = self.edge_fa.align_features_torch(
            features, scene_info
        )
        
        # 步骤5: 二级置信度计算（Edge-CAW）
        confidence_info = self.edge_caw.calculate_confidence(
            data, scene_info
        )
        
        # 步骤6: 多模态特征融合
        fused_feature = self.edge_caw.fuse_features(
            aligned_features,
            confidence_info['modality_confidence'],
            scene_info
        )
        
        # 步骤7: 置信度耦合聚类（Edge-CKMeans）
        clustering_iter = self.edge_dem.get_clustering_iterations()
        cluster_labels, cluster_centers, cluster_confs = self._cluster(
            fused_feature.detach().cpu().numpy(),
            confidence_info['modality_confidence'],
            clustering_iter
        )
        
        # 步骤8: 分类预测（可选）
        predictions = self.classifier(fused_feature)
        
        # 计算推理延迟
        latency = (time.time() - start_time) * 1000  # ms
        
        # 更新统计
        self._update_stats(latency, power_mode)
        
        # 构建结果
        result = {
            'predictions': predictions,
            'cluster_labels': cluster_labels,
            'cluster_centers': cluster_centers,
            'cluster_confidences': cluster_confs,
            'modality_confidences': confidence_info['modality_confidence'],
            'fused_confidence': confidence_info['fused_confidence'],
            'scene_info': scene_info,
            'power_mode': power_mode,
            'latency': latency,
            'fps': 1000.0 / latency if latency > 0 else 0.0,
            'memory_usage': self._estimate_memory_usage()
        }
        
        if return_intermediates:
            result.update({
                'aligned_features': aligned_features,
                'fused_feature': fused_feature,
                'active_modalities': active_modalities,
                'views_count': views_count
            })
        
        return result
    
    def _detect_scene(self, data: Dict) -> Dict:
        """场景检测（简化版）"""
        # 转换为numpy格式用于Edge-SAD
        scene_data = {}
        
        if data.get('rgb') is not None:
            # RGB [B, 3, H, W] -> [H, W, 3]
            rgb_np = data['rgb'][0].permute(1, 2, 0).cpu().numpy()
            scene_data['rgb'] = rgb_np
        
        if data.get('thermal') is not None:
            # 热成像 [B, 1, H, W] -> [H, W]
            thermal_np = data['thermal'][0, 0].cpu().numpy()
            scene_data['thermal'] = thermal_np
        
        if data.get('audio') is not None:
            # 音频 [B, T]
            audio_np = data['audio'][0].cpu().numpy()
            scene_data['audio'] = audio_np
        
        # 调用Edge-SAD
        scene_info = self.edge_sad.detect_scene(scene_data)
        
        return scene_info
    
    def _extract_rgb_features(self, rgb: torch.Tensor, views_count: int) -> torch.Tensor:
        """提取RGB特征（多视角）"""
        # 根据视角数量调整
        if views_count == 1:
            # 单视角：直接提取
            features = self.rgb_extractor(rgb)
        else:
            # 多视角：数据增强
            features_list = []
            for i in range(views_count):
                # 简化的视角变换（实际应使用更复杂的数据增强）
                if i == 0:
                    # 原始视角
                    aug_rgb = rgb
                elif i == 1:
                    # 水平翻转
                    aug_rgb = torch.flip(rgb, dims=[3])
                else:
                    # 轻微旋转
                    aug_rgb = torch.rot90(rgb, k=1, dims=[2, 3])
                
                features = self.rgb_extractor(aug_rgb)
                features_list.append(features)
            
            # 平均多视角特征
            features = torch.stack(features_list, dim=0).mean(dim=0)
        
        return features
    
    def _extract_thermal_features(self, thermal: torch.Tensor, views_count: int) -> torch.Tensor:
        """提取热成像特征（多视角）"""
        # 将单通道热成像转换为3通道（MobileNetV2输入）
        thermal_3ch = thermal.repeat(1, 3, 1, 1)
        
        if views_count == 1:
            features = self.thermal_extractor(thermal_3ch)
        else:
            features_list = []
            for i in range(views_count):
                if i == 0:
                    aug_thermal = thermal_3ch
                elif i == 1:
                    # Gamma校正（模拟）
                    aug_thermal = torch.pow(thermal_3ch, 0.8)
                else:
                    # 对比度增强（模拟）
                    aug_thermal = (thermal_3ch - 0.5) * 1.2 + 0.5
                
                features = self.thermal_extractor(aug_thermal)
                features_list.append(features)
            
            features = torch.stack(features_list, dim=0).mean(dim=0)
        
        return features
    
    def _extract_audio_features(self, audio: torch.Tensor, views_count: int) -> torch.Tensor:
        """提取音频特征（多视角）"""
        if views_count == 1:
            features = self.audio_extractor(audio)
        else:
            features_list = []
            for i in range(views_count):
                if i == 0:
                    aug_audio = audio
                elif i == 1:
                    # 添加轻微噪声（模拟）
                    noise = torch.randn_like(audio) * 0.01
                    aug_audio = audio + noise
                else:
                    # 时间偏移（模拟）
                    shift = 10
                    aug_audio = torch.roll(audio, shifts=shift, dims=1)
                
                features = self.audio_extractor(aug_audio)
                features_list.append(features)
            
            features = torch.stack(features_list, dim=0).mean(dim=0)
        
        return features
    
    def _cluster(
        self,
        features: np.ndarray,
        confidences: Dict[str, float],
        iterations: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """置信度耦合聚类"""
        # 设置迭代次数
        self.edge_ckmeans.set_params(max_iter=iterations)
        
        # 执行聚类
        labels, centers, cluster_confs = self.edge_ckmeans.fit_predict(
            features,
            confidences=np.array(list(confidences.values())),
            low_power_mode=(iterations < 10)
        )
        
        return labels, centers, cluster_confs
    
    def _update_stats(self, latency: float, power_mode: str):
        """更新统计信息"""
        self.stats['total_inferences'] += 1
        self.stats['total_time'] += latency
        
        if power_mode == 'high_performance':
            self.stats['high_perf_count'] += 1
        else:
            self.stats['low_power_count'] += 1
    
    def _estimate_memory_usage(self) -> float:
        """估算内存占用（MB）"""
        # 简化估算
        return 50.0  # 假设50MB
    
    def get_stats(self) -> Dict:
        """获取统计信息"""
        total_inferences = self.stats['total_inferences']
        
        if total_inferences > 0:
            avg_latency = self.stats['total_time'] / total_inferences
            avg_fps = 1000.0 / avg_latency if avg_latency > 0 else 0.0
        else:
            avg_latency = 0.0
            avg_fps = 0.0
        
        return {
            'total_inferences': total_inferences,
            'avg_latency_ms': avg_latency,
            'avg_fps': avg_fps,
            'high_perf_ratio': self.stats['high_perf_count'] / total_inferences if total_inferences > 0 else 0.0,
            'low_power_ratio': self.stats['low_power_count'] / total_inferences if total_inferences > 0 else 0.0
        }
    
    def reset_stats(self):
        """重置统计信息"""
        self.stats = {
            'total_inferences': 0,
            'total_time': 0.0,
            'high_perf_count': 0,
            'low_power_count': 0
        }
    
    def enable_quantization(self):
        """启用量化"""
        self.rgb_extractor.enable_quantization_sim()
        self.thermal_extractor.enable_quantization_sim()
    
    def disable_quantization(self):
        """禁用量化"""
        self.rgb_extractor.disable_quantization_sim()
        self.thermal_extractor.disable_quantization_sim()
    
    def freeze_backbone(self):
        """冻结特征提取器（用于少样本训练）"""
        for param in self.rgb_extractor.parameters():
            param.requires_grad = False
        for param in self.thermal_extractor.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        """解冻特征提取器"""
        for param in self.rgb_extractor.parameters():
            param.requires_grad = True
        for param in self.thermal_extractor.parameters():
            param.requires_grad = True
    
    def get_model_info(self) -> Dict:
        """获取模型信息"""
        return {
            'rgb_extractor_size_mb': self.rgb_extractor.get_model_size(),
            'thermal_extractor_size_mb': self.thermal_extractor.get_model_size(),
            'rgb_params': self.rgb_extractor.get_num_parameters(),
            'thermal_params': self.thermal_extractor.get_num_parameters(),
            'total_params': sum(p.numel() for p in self.parameters()),
            'trainable_params': sum(p.numel() for p in self.parameters() if p.requires_grad)
        }


# 导出
__all__ = ['EdgeHMCVModel']

"""
Edge-SAD场景自适应判断模块
基于数据质化特征自动判断场景并计算场景适配系数α_v
"""

import numpy as np
from typing import Dict, Tuple, List


class EdgeSAD:
    """场景自适应判断模块（Edge-Scene Adaptive Detection）
    
    基于数据质化特征自动判断场景：
    - 白天/阴天/夜间/高噪声/低温差
    - 自适应计算场景适配系数α_v
    - 支持模态缺失场景
    """
    
    def __init__(self, config: Dict):
        """
        Args:
            config: 配置字典，包含场景阈值参数
        """
        self.config = config
        self.thresholds = config.get('scene_adaptation', {}).get('thresholds', {})
        self.scenarios = config.get('scene_adaptation', {}).get('scenarios', [])
    
    def detect_scene(self, data: Dict) -> Dict:
        """场景自适应判断
        
        Args:
            data: 数据字典，包含rgb/thermal/audio和views
        
        Returns:
            dict: {
                'scene_type': 场景类型,
                'alpha_rgb': RGB场景适配系数,
                'alpha_thermal': 热成像场景适配系数,
                'alpha_audio': 音频场景适配系数,
                'scene_confidence': 场景判断置信度,
                'scene_features': 场景特征向量
            }
        """
        scene_info = {
            'scene_type': 'unknown',
            'alpha_rgb': 0.33,
            'alpha_thermal': 0.33,
            'alpha_audio': 0.34,
            'scene_confidence': 0.5,
            'scene_features': {}
        }
        
        # 提取场景特征
        features = self._extract_scene_features(data)
        scene_info['scene_features'] = features
        
        # RGB场景分析
        if features.get('rgb_brightness') is not None:
            rgb_scene, rgb_alpha = self._analyze_rgb_scene(features['rgb_brightness'])
            scene_info['alpha_rgb'] = rgb_alpha
            if scene_info['scene_type'] == 'unknown':
                scene_info['scene_type'] = rgb_scene
        
        # 热成像场景分析
        if features.get('thermal_temp_diff') is not None:
            thermal_scene, thermal_alpha = self._analyze_thermal_scene(features['thermal_temp_diff'])
            scene_info['alpha_thermal'] = thermal_alpha
            if scene_info['scene_type'] == 'unknown' or scene_info['scene_type'] in ['daylight', 'cloudy']:
                # 如果RGB判断为白天/阴天，热成像可以提供补充信息
                if thermal_scene == 'low_temp_diff':
                    # 低温差场景，降低RGB权重
                    scene_info['alpha_rgb'] *= 0.7
                    scene_info['alpha_thermal'] = 0.5
                elif thermal_scene == 'high':
                    scene_info['alpha_thermal'] = 0.5
        
        # 音频场景分析
        if features.get('audio_snr') is not None:
            audio_scene, audio_alpha = self._analyze_audio_scene(features['audio_snr'])
            scene_info['alpha_audio'] = audio_alpha
            if scene_info['scene_type'] == 'unknown':
                scene_info['scene_type'] = audio_scene
        
        # 计算最终场景判断（加权融合）
        scene_info = self._fuse_scene_decisions(scene_info, features)
        
        # 计算场景判断置信度
        scene_info['scene_confidence'] = self._calculate_scene_confidence(scene_info, features)
        
        # 归一化适配系数
        total_alpha = scene_info['alpha_rgb'] + scene_info['alpha_thermal'] + scene_info['alpha_audio']
        if total_alpha > 0:
            scene_info['alpha_rgb'] /= total_alpha
            scene_info['alpha_thermal'] /= total_alpha
            scene_info['alpha_audio'] /= total_alpha
        
        return scene_info
    
    def _extract_scene_features(self, data: Dict) -> Dict:
        """提取场景特征"""
        features = {}
        
        # RGB亮度特征
        if data.get('rgb') is not None:
            features['rgb_brightness'] = float(np.mean(data['rgb']) * 255)
        
        # 热成像温差特征
        if data.get('thermal') is not None:
            thermal = data['thermal']
            if len(thermal.shape) == 3:
                thermal = np.mean(thermal, axis=2)  # 转为灰度
            features['thermal_temp_diff'] = float(np.max(thermal) - np.min(thermal)) * 255
        
        # 音频信噪比特征
        if data.get('audio') is not None:
            audio = data['audio']
            # 估算信噪比
            signal_power = np.mean(audio ** 2)
            if len(audio) > 100:
                noise_estimate = np.var(audio[-100:])  # 使用尾部估算噪声
            else:
                noise_estimate = np.var(audio) * 0.1
            snr = 10 * np.log10(signal_power / (noise_estimate + 1e-10))
            features['audio_snr'] = snr
        
        # 视角增强特征（用于辅助场景判断）
        if data.get('views') is not None:
            views = data['views']
            
            # RGB视角特征
            if 'rgb' in views and 'confidence' in views['rgb']:
                rgb_conf = views['rgb']['confidence']
                features['rgb_view_confidence'] = [
                    rgb_conf.get('view_0', 0.5),
                    rgb_conf.get('view_1', 0.5),
                    rgb_conf.get('view_2', 0.5)
                ]
            
            # 热成像视角特征
            if 'thermal' in views and 'confidence' in views['thermal']:
                thermal_conf = views['thermal']['confidence']
                features['thermal_view_confidence'] = [
                    thermal_conf.get('view_0', 0.5),
                    thermal_conf.get('view_1', 0.5),
                    thermal_conf.get('view_2', 0.5)
                ]
            
            # 音频视角特征
            if 'audio' in views and 'confidence' in views['audio']:
                audio_conf = views['audio']['confidence']
                features['audio_view_confidence'] = [
                    audio_conf.get('view_0', 0.5),
                    audio_conf.get('view_1', 0.5),
                    audio_conf.get('view_2', 0.5)
                ]
        
        return features
    
    def _analyze_rgb_scene(self, brightness: float) -> Tuple[str, float]:
        """分析RGB场景
        
        Args:
            brightness: 图像亮度[0, 255]
        
        Returns:
            (scene_type, alpha): 场景类型和适配系数
        """
        thresholds = self.thresholds.get('rgb_brightness', [80, 120, 160])
        
        if brightness >= thresholds[2]:  # >= 160: 白天
            return 'daylight', 0.7
        elif brightness >= thresholds[1]:  # 120-160: 阴天
            return 'cloudy', 0.6
        elif brightness >= thresholds[0]:  # 80-120: 弱光
            return 'daylight', 0.5
        else:  # < 80: 夜间
            return 'night', 0.3
    
    def _analyze_thermal_scene(self, temp_diff: float) -> Tuple[str, float]:
        """分析热成像场景
        
        Args:
            temp_diff: 热成像温差
        
        Returns:
            (scene_type, alpha): 场景类型和适配系数
        """
        thresholds = self.thresholds.get('thermal_temp_diff', [5, 10, 15])
        
        if temp_diff >= thresholds[2]:  # >= 15: 高温差
            return 'high', 0.6
        elif temp_diff >= thresholds[1]:  # 10-15: 中温差
            return 'medium', 0.5
        elif temp_diff >= thresholds[0]:  # 5-10: 低温差
            return 'low', 0.4
        else:  # < 5: 极低温差
            return 'low_temp_diff', 0.3
    
    def _analyze_audio_scene(self, snr: float) -> Tuple[str, float]:
        """分析音频场景
        
        Args:
            snr: 信噪比（dB）
        
        Returns:
            (scene_type, alpha): 场景类型和适配系数
        """
        thresholds = self.thresholds.get('audio_snr', [10, 20, 30])
        
        if snr >= thresholds[2]:  # >= 30dB: 优质
            return 'good', 0.6
        elif snr >= thresholds[1]:  # 20-30dB: 中等
            return 'medium', 0.5
        elif snr >= thresholds[0]:  # 10-20dB: 较差
            return 'poor', 0.4
        else:  # < 10dB: 高噪声
            return 'noisy', 0.3
    
    def _fuse_scene_decisions(self, scene_info: Dict, features: Dict) -> Dict:
        """融合各模态的场景判断"""
        # 如果已经是明确场景，不再修改
        if scene_info['scene_type'] not in ['unknown', 'daylight', 'cloudy']:
            return scene_info
        
        # 基于特征向量进行场景分类（简化版KNN）
        feature_vector = []
        
        if features.get('rgb_brightness') is not None:
            feature_vector.append(features['rgb_brightness'] / 255.0)
        else:
            feature_vector.append(0.5)  # 缺失时用中性值
        
        if features.get('thermal_temp_diff') is not None:
            feature_vector.append(features['thermal_temp_diff'] / 255.0)
        else:
            feature_vector.append(0.5)
        
        if features.get('audio_snr') is not None:
            # 归一化SNR到[0,1]
            feature_vector.append(min(features['audio_snr'] / 40.0, 1.0))
        else:
            feature_vector.append(0.5)
        
        # 简化场景模板
        scene_templates = {
            'daylight': [0.8, 0.6, 0.6],      # 高亮度、中温差、中等SNR
            'cloudy': [0.5, 0.6, 0.5],        # 中亮度、中温差、中等SNR
            'night': [0.2, 0.7, 0.4],          # 低亮度、高温差、低SNR
            'noisy': [0.5, 0.5, 0.2],          # 中亮度、中温差、高噪声
            'low_temp_diff': [0.5, 0.2, 0.5]   # 中亮度、极低温差、中等SNR
        }
        
        # 计算与各模板的距离
        min_distance = float('inf')
        best_scene = 'unknown'
        
        for scene, template in scene_templates.items():
            distance = np.sqrt(sum((f - t) ** 2 for f, t in zip(feature_vector, template)))
            if distance < min_distance:
                min_distance = distance
                best_scene = scene
        
        # 根据距离调整适配系数
        if best_scene != 'unknown':
            scene_info['scene_type'] = best_scene
            
            # 根据场景调整权重
            if best_scene == 'night':
                scene_info['alpha_rgb'] *= 0.5  # 夜间降低RGB权重
                scene_info['alpha_thermal'] = 0.6  # 提升热成像权重
            elif best_scene == 'noisy':
                scene_info['alpha_audio'] *= 0.5  # 高噪声降低音频权重
            elif best_scene == 'low_temp_diff':
                scene_info['alpha_thermal'] *= 0.4  # 低温差降低热成像权重
                scene_info['alpha_rgb'] = 0.5
        
        return scene_info
    
    def _calculate_scene_confidence(self, scene_info: Dict, features: Dict) -> float:
        """计算场景判断置信度"""
        # 基于特征质量和一致性计算置信度
        
        confidence = 0.5  # 基础置信度
        
        # 特征质量评分
        if features.get('rgb_view_confidence') is not None:
            rgb_quality = np.mean(features['rgb_view_confidence'])
            confidence = confidence * 0.5 + rgb_quality * 0.5
        
        if features.get('thermal_view_confidence') is not None:
            thermal_quality = np.mean(features['thermal_view_confidence'])
            confidence = confidence * 0.7 + thermal_quality * 0.3
        
        if features.get('audio_view_confidence') is not None:
            audio_quality = np.mean(features['audio_view_confidence'])
            confidence = confidence * 0.7 + audio_quality * 0.3
        
        # 模态一致性调整
        modality_count = 0
        if features.get('rgb_brightness') is not None:
            modality_count += 1
        if features.get('thermal_temp_diff') is not None:
            modality_count += 1
        if features.get('audio_snr') is not None:
            modality_count += 1
        
        # 模态越多，置信度越高
        confidence *= (0.5 + 0.5 * modality_count / 3.0)
        
        return min(confidence, 1.0)
    
    def get_adaptation_weights(self, scene_info: Dict) -> Dict[str, float]:
        """获取自适应权重
        
        Args:
            scene_info: 场景信息字典
        
        Returns:
            dict: {'rgb': alpha_rgb, 'thermal': alpha_thermal, 'audio': alpha_audio}
        """
        return {
            'rgb': scene_info['alpha_rgb'],
            'thermal': scene_info['alpha_thermal'],
            'audio': scene_info['alpha_audio']
        }

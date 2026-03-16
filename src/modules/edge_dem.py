"""
Edge-DEM动态能耗管理模块
实现特征显著性评估→动态模式切换→能耗降低
"""

import numpy as np
import time
from typing import Dict, List, Tuple, Optional
import psutil


class EdgeDEM:
    """动态能耗管理模块（Edge-Dynamic Energy Management）
    
    核心功能：
    1. 特征显著性评估：计算可见光边缘密度、热成像热区占比、音频有效信号占比
    2. 双模式切换：高性能模式 vs 低功耗模式
    3. 能耗优化：特征不明显时自动切低功耗
    
    能耗指标：
    - 高性能模式：全模态/3视角/20次聚类/30FPS，约2.5W
    - 低功耗模式：单核心模态/1视角/5次聚类/5FPS，约0.5W
    """
    
    def __init__(self, config: Dict):
        """
        Args:
            config: 配置字典
        """
        self.config = config
        dem_config = config.get('energy_management', {})
        
        # 性能阈值
        self.performance_thresholds = dem_config.get('significance_threshold', 0.3)
        
        # 双模式配置
        self.power_modes = {
            'high_performance': {
                'modalities': ['rgb', 'thermal', 'audio'],
                'views': 3,
                'clustering_iter': 20,
                'target_fps': 30,
                'power_consumption': 2.5,  # 假设功耗（W）
                'description': '全模态+3视角+20次聚类'
            },
            'low_power': {
                'modalities': ['thermal'],  # 仅热成像
                'views': 1,
                'clustering_iter': 5,
                'target_fps': 5,
                'power_consumption': 0.5,  # 假设功耗（W）
                'description': '单模态+1视角+5次聚类'
            }
        }
        
        # 当前模式
        self.current_mode = 'high_performance'
        self.mode_switch_time = time.time()
        self.mode_stability = 5  # 模式切换稳定性时间（秒）
        
        # 能耗统计
        self.energy_stats = {
            'total_frames': 0,
            'high_perf_frames': 0,
            'low_power_frames': 0,
            'total_energy': 0.0,
            'avg_fps': 0.0,
            'avg_latency': 0.0
        }
        
        # 特征显著性缓存
        self.significance_history = []
        self.history_size = 10
    
    def determine_power_mode(
        self,
        data: Dict,
        scene_info: Optional[Dict] = None,
        modality_confs: Optional[Dict] = None,
        cluster_confs: Optional[np.ndarray] = None,
        force_mode: Optional[str] = None
    ) -> str:
        """决定功耗模式
        
        Args:
            data: 数据字典
            scene_info: 场景信息
            modality_confs: 模态置信度
            cluster_confs: 聚类置信度
            force_mode: 强制模式（可选）
        
        Returns:
            str: 'high_performance' 或 'low_power'
        """
        # 如果强制指定模式
        if force_mode is not None:
            self.current_mode = force_mode
            self.mode_switch_time = time.time()
            return self.current_mode
        
        # 计算特征显著性
        feature_significance = self.calculate_feature_significance(
            data,
            scene_info
        )
        
        # 缓存显著性历史
        self.significance_history.append(feature_significance)
        if len(self.significance_history) > self.history_size:
            self.significance_history.pop(0)
        
        # 综合判断场景复杂度
        scene_complexity = feature_significance
        
        # 考虑模态置信度
        if modality_confs:
            avg_confidence = np.mean(list(modality_confs.values()))
            scene_complexity *= avg_confidence
        
        # 考虑聚类置信度
        if cluster_confs is not None and len(cluster_confs) > 0:
            avg_cluster_conf = np.mean(cluster_confs)
            scene_complexity *= avg_cluster_conf
        
        # 检查模式切换稳定性
        current_time = time.time()
        time_since_switch = current_time - self.mode_switch_time
        
        if time_since_switch < self.mode_stability:
            # 稳定性时间内不切换，除非模式极不匹配
            if scene_complexity < 0.2 and self.current_mode == 'high_performance':
                # 特征极低，强制切换
                self.current_mode = 'low_power'
                self.mode_switch_time = current_time
            elif scene_complexity > 0.7 and self.current_mode == 'low_power':
                # 特征极高，强制切换
                self.current_mode = 'high_performance'
                self.mode_switch_time = current_time
            
            return self.current_mode
        
        # 基于显著性历史判断（平滑切换）
        if len(self.significance_history) >= 3:
            avg_significance = np.mean(self.significance_history[-5:])
            
            if avg_significance < self.performance_thresholds:
                # 特征不明显，切换到低功耗模式
                self.current_mode = 'low_power'
                self.mode_switch_time = current_time
            elif avg_significance > self.performance_thresholds + 0.2:
                # 特征明显，使用高性能模式
                self.current_mode = 'high_performance'
                self.mode_switch_time = current_time
        
        # 更新能耗统计
        self._update_energy_stats(scene_complexity)
        
        return self.current_mode
    
    def calculate_feature_significance(
        self,
        data: Dict,
        scene_info: Optional[Dict] = None
    ) -> float:
        """计算特征显著性
        
        综合评估：
        1. 可见光边缘密度
        2. 热成像热区占比
        3. 音频有效信号占比
        4. 视角增强置信度
        """
        significance_scores = []
        weights = []
        
        # 1. RGB边缘密度
        if data.get('rgb') is not None:
            edge_density, edge_score = self._calculate_rgb_edge_density(data['rgb'])
            significance_scores.append(edge_score)
            weights.append(1.0)
        
        # 2. 热成像热区占比
        if data.get('thermal') is not None:
            thermal_ratio, thermal_score = self._calculate_thermal_significance(data['thermal'])
            significance_scores.append(thermal_score)
            weights.append(1.0)
        
        # 3. 音频有效信号占比
        if data.get('audio') is not None:
            audio_ratio, audio_score = self._calculate_audio_significance(data['audio'])
            significance_scores.append(audio_score)
            weights.append(1.0)
        
        # 4. 视角增强置信度
        if data.get('views') is not None:
            view_scores = self._calculate_view_significance(data['views'])
            significance_scores.append(view_scores)
            weights.append(0.5)  # 较低权重
        
        # 场景修正因子
        scene_weight = 1.0
        if scene_info is not None:
            scene_type = scene_info.get('scene_type', 'unknown')
            
            if scene_type == 'night':
                scene_weight = 0.8  # 夜间降低显著性
            elif scene_type == 'noisy':
                scene_weight = 0.7  # 高噪声降低显著性
            elif scene_type == 'low_temp_diff':
                scene_weight = 0.7  # 低温差降低显著性
        
        # 加权平均
        if significance_scores and sum(weights) > 0:
            significance = np.average(significance_scores, weights=weights)
            significance *= scene_weight
        else:
            significance = 0.5  # 默认值
        
        return np.clip(significance, 0, 1)
    
    def _calculate_rgb_edge_density(self, rgb_image: np.ndarray) -> Tuple[float, float]:
        """计算RGB边缘密度
        
        Returns:
            (edge_density, edge_score): 边缘密度和归一化得分
        """
        # 转换为灰度图
        if len(rgb_image.shape) == 3:
            gray = (rgb_image * 255).astype(np.uint8)
            gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)
        else:
            gray = (rgb_image * 255).astype(np.uint8)
        
        # Canny边缘检测
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        
        # 归一化得分（假设理想边缘密度在0.1-0.3之间）
        edge_score = min(edge_density / 0.2, 1.0)
        
        return edge_density, edge_score
    
    def _calculate_thermal_significance(self, thermal_image: np.ndarray) -> Tuple[float, float]:
        """计算热成像热区占比
        
        Returns:
            (thermal_ratio, thermal_score): 热区占比和归一化得分
        """
        # 转换为灰度图
        if len(thermal_image.shape) == 3:
            thermal = np.mean(thermal_image, axis=2)
        else:
            thermal = thermal_image.copy()
        
        thermal = (thermal * 255).astype(np.uint8)
        
        # 定义热区为高于平均+1标准差的区域
        mean_temp = np.mean(thermal)
        std_temp = np.std(thermal)
        hot_threshold = mean_temp + std_temp
        
        hot_mask = thermal > hot_threshold
        hot_ratio = np.sum(hot_mask) / thermal.size
        
        # 归一化得分（假设理想热区占比在0.1-0.4之间）
        thermal_score = min(hot_ratio / 0.3, 1.0)
        
        return hot_ratio, thermal_score
    
    def _calculate_audio_significance(self, audio_data: np.ndarray) -> Tuple[float, float]:
        """计算音频有效信号占比
        
        Returns:
            (audio_ratio, audio_score): 有效信号占比和归一化得分
        """
        # 计算信号强度
        signal_strength = np.abs(audio_data)
        
        # 定义有效信号为高于平均强度的区域
        mean_strength = np.mean(signal_strength)
        effective_mask = signal_strength > mean_strength
        effective_ratio = np.sum(effective_mask) / len(audio_data)
        
        # 归一化得分（假设理想有效信号占比在0.2-0.5之间）
        audio_score = min(effective_ratio / 0.4, 1.0)
        
        return effective_ratio, audio_score
    
    def _calculate_view_significance(self, views: Dict) -> float:
        """计算视角增强显著性"""
        total_confidence = 0.0
        count = 0
        
        for modality in ['rgb', 'thermal', 'audio']:
            if modality in views:
                modality_views = views[modality]
                
                # 获取各视角置信度
                for view_key in ['view_0', 'view_1', 'view_2']:
                    if view_key in modality_views:
                        view_data = modality_views[view_key]
                        
                        # 检查是否有预计算的置信度
                        if 'confidence' in modality_views and isinstance(modality_views['confidence'], dict):
                            conf = modality_views['confidence'].get(view_key, 0.5)
                        else:
                            # 计算特征范数作为置信度
                            norm = np.linalg.norm(view_data)
                            conf = np.tanh(norm / 10.0)
                        
                        total_confidence += conf
                        count += 1
        
        if count > 0:
            return total_confidence / count
        
        return 0.5
    
    def _update_energy_stats(self, scene_complexity: float):
        """更新能耗统计"""
        mode_config = self.power_modes[self.current_mode]
        
        self.energy_stats['total_frames'] += 1
        
        if self.current_mode == 'high_performance':
            self.energy_stats['high_perf_frames'] += 1
        else:
            self.energy_stats['low_power_frames'] += 1
        
        # 累积能耗（假设帧率）
        current_fps = self.get_target_fps()
        frame_energy = mode_config['power_consumption'] / current_fps
        self.energy_stats['total_energy'] += frame_energy
        
        # 更新平均FPS和延迟
        total_energy = self.energy_stats['total_energy']
        total_frames = self.energy_stats['total_frames']
        
        if total_frames > 0:
            self.energy_stats['avg_fps'] = total_frames * current_fps / (total_frames * 1.0)
            self.energy_stats['avg_latency'] = 1000.0 / current_fps  # ms
    
    def get_mode_config(self) -> Dict:
        """获取当前模式配置"""
        return self.power_modes[self.current_mode]
    
    def get_power_consumption(self) -> float:
        """获取当前功耗（W）"""
        return self.power_modes[self.current_mode]['power_consumption']
    
    def get_target_fps(self) -> float:
        """获取目标FPS"""
        return self.power_modes[self.current_mode]['target_fps']
    
    def get_active_modalities(self) -> List[str]:
        """获取活跃模态列表"""
        return self.power_modes[self.current_mode]['modalities']
    
    def get_views_count(self) -> int:
        """获取视角数量"""
        return self.power_modes[self.current_mode]['views']
    
    def get_clustering_iterations(self) -> int:
        """获取聚类迭代次数"""
        return self.power_modes[self.current_mode]['clustering_iter']
    
    def get_energy_stats(self) -> Dict:
        """获取能耗统计信息"""
        stats = self.energy_stats.copy()
        
        # 计算节能比例
        total_frames = stats['total_frames']
        if total_frames > 0:
            low_power_ratio = stats['low_power_frames'] / total_frames
            high_power_ratio = stats['high_perf_frames'] / total_frames
            
            # 假设全高性能模式的总能耗
            high_perf_power = self.power_modes['high_performance']['power_consumption']
            low_power_power = self.power_modes['low_power']['power_consumption']
            
            energy_saving = (high_power_ratio * high_perf_power + 
                           low_power_ratio * low_power_power) / high_perf_power
            stats['energy_saving_ratio'] = 1.0 - energy_saving
            stats['energy_saving_percent'] = stats['energy_saving_ratio'] * 100
        else:
            stats['energy_saving_ratio'] = 0.0
            stats['energy_saving_percent'] = 0.0
        
        return stats
    
    def reset_stats(self):
        """重置能耗统计"""
        self.energy_stats = {
            'total_frames': 0,
            'high_perf_frames': 0,
            'low_power_frames': 0,
            'total_energy': 0.0,
            'avg_fps': 0.0,
            'avg_latency': 0.0
        }
        self.significance_history = []
    
    def set_mode(self, mode: str):
        """强制设置模式"""
        if mode in self.power_modes:
            self.current_mode = mode
            self.mode_switch_time = time.time()
    
    def get_mode(self) -> str:
        """获取当前模式"""
        return self.current_mode
    
    def is_high_performance(self) -> bool:
        """判断是否高性能模式"""
        return self.current_mode == 'high_performance'
    
    def is_low_power(self) -> bool:
        """判断是否低功耗模式"""
        return self.current_mode == 'low_power'
    
    def get_system_info(self) -> Dict:
        """获取系统信息"""
        # CPU使用率
        cpu_percent = psutil.cpu_percent(interval=0.1)
        
        # 内存使用情况
        memory = psutil.virtual_memory()
        
        # GPU信息（如果可用）
        gpu_info = self._get_gpu_info()
        
        return {
            'cpu_percent': cpu_percent,
            'memory_used_gb': memory.used / (1024 ** 3),
            'memory_total_gb': memory.total / (1024 ** 3),
            'memory_percent': memory.percent,
            'gpu_info': gpu_info
        }
    
    def _get_gpu_info(self) -> Dict:
        """获取GPU信息（简化版）"""
        gpu_info = {
            'available': False,
            'gpu_percent': 0,
            'memory_used_gb': 0,
            'memory_total_gb': 0
        }
        
        try:
            import GPUtil
            gpus = GPUtil.getGPUs()
            if gpus:
                gpu = gpus[0]
                gpu_info['available'] = True
                gpu_info['gpu_percent'] = gpu.load * 100
                gpu_info['memory_used_gb'] = gpu.memoryUsed / 1024
                gpu_info['memory_total_gb'] = gpu.memoryTotal / 1024
        except ImportError:
            pass
        
        return gpu_info

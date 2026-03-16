"""
数据加载器
支持少样本场景的N-way K-shot数据加载
"""

import numpy as np
from torch.utils.data import DataLoader, SubsetRandomSampler
from torch.utils.data.distributed import DistributedSampler
from typing import List, Dict, Optional, Tuple
import random
import copy


class DataLoader:
    """多模态生物体数据加载器
    
    支持：
    - N-way K-shot元学习采样
    - 模态缺失处理
    - 分布式训练支持
    """
    
    def __init__(
        self,
        dataset,
        batch_size: int = 16,
        num_workers: int = 4,
        is_distributed: bool = False,
        shots: int = 5,
        ways: int = 5,
        support_set_ratio: float = 0.7
    ):
        """
        Args:
            dataset: MultimodalDataset实例
            batch_size: 批次大小
            num_workers: 工作进程数
            is_distributed: 是否分布式训练
            shots: K-shot设置
            ways: N-way设置
            support_set_ratio: 支持集/查询集划分比例
        """
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.is_distributed = is_distributed
        self.shots = shots
        self.ways = ways
        self.support_set_ratio = support_set_ratio
        
        # 构建episode采样器
        self.episode_sampler = EpisodeSampler(
            dataset=dataset,
            shots=shots,
            ways=ways,
            support_set_ratio=support_set_ratio
        )
    
    def get_episode_loader(self, num_episodes: int = 100) -> DataLoader:
        """获取episode数据加载器（用于元学习）
        
        Args:
            num_episodes: episode数量
        
        Returns:
            DataLoader: episode数据加载器
        """
        episode_dataset = EpisodeDataset(
            sampler=self.episode_sampler,
            num_episodes=num_episodes
        )
        
        # 构建PyTorch数据加载器
        sampler = DistributedSampler(episode_dataset) if self.is_distributed else None
        
        loader = torch.utils.data.DataLoader(
            episode_dataset,
            batch_size=1,  # episode级别批处理
            shuffle=(sampler is None),
            num_workers=self.num_workers,
            sampler=sampler,
            collate_fn=self._episode_collate_fn
        )
        
        return loader
    
    def get_standard_loader(self, shuffle: bool = True) -> DataLoader:
        """获取标准数据加载器（用于常规训练）
        
        Args:
            shuffle: 是否打乱
        
        Returns:
            DataLoader: 标准数据加载器
        """
        sampler = DistributedSampler(self.dataset) if self.is_distributed else None
        
        loader = torch.utils.data.DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            shuffle=(sampler is None),
            num_workers=self.num_workers,
            sampler=sampler,
            collate_fn=collate_fn  # 使用之前的collate_fn
        )
        
        return loader
    
    def _episode_collate_fn(self, batch: List[Dict]) -> Dict:
        """Episode批处理函数"""
        # batch中每个元素是一个episode（support_set + query_set）
        episode = batch[0]  # 批次大小为1
        
        return episode


class EpisodeSampler:
    """Episode采样器（用于元学习）
    
    实现N-way K-shot采样
    """
    
    def __init__(
        self,
        dataset,
        shots: int = 5,
        ways: int = 5,
        support_set_ratio: float = 0.7
    ):
        """
        Args:
            dataset: MultimodalDataset实例
            shots: 每个类别的样本数（K-shot）
            ways: 类别数（N-way）
            support_set_ratio: 支持集比例
        """
        self.dataset = dataset
        self.shots = shots
        self.ways = ways
        self.support_set_ratio = support_set_ratio
        
        # 构建类别到样本索引的映射
        self.class_to_indices = self._build_class_mapping()
    
    def _build_class_mapping(self) -> Dict[int, List[int]]:
        """构建类别到样本索引的映射"""
        class_to_indices = {}
        
        for idx in range(len(self.dataset)):
            sample = self.dataset[idx]
            label = sample['label']
            
            if label not in class_to_indices:
                class_to_indices[label] = []
            class_to_indices[label].append(idx)
        
        return class_to_indices
    
    def sample_episode(self) -> Dict:
        """采样一个episode
        
        Returns:
            dict: {
                'support_set': 支持集（N-way K-shot），
                'query_set': 查询集（剩余样本）,
                'classes': 类别列表
            }
        """
        # 随机选择N个类别
        available_classes = list(self.class_to_indices.keys())
        selected_classes = random.sample(available_classes, self.ways)
        
        support_set = []
        query_set = []
        
        for cls in selected_classes:
            class_indices = self.class_to_indices[cls]
            
            # 确保有足够的样本
            if len(class_indices) < self.shots + 1:
                continue
            
            # 随机打乱
            random.shuffle(class_indices)
            
            # 支持集：前K个样本
            support_indices = class_indices[:self.shots]
            support_set.extend([self.dataset[idx] for idx in support_indices])
            
            # 查询集：后M个样本
            query_indices = class_indices[self.shots:self.shots + max(1, len(class_indices) // 5)]
            query_set.extend([self.dataset[idx] for idx in query_indices])
        
        return {
            'support_set': support_set,
            'query_set': query_set,
            'classes': selected_classes
        }


class EpisodeDataset:
    """Episode数据集（包装EpisodeSampler）"""
    
    def __init__(self, sampler: EpisodeSampler, num_episodes: int = 100):
        """
        Args:
            sampler: EpisodeSampler实例
            num_episodes: episode数量
        """
        self.sampler = sampler
        self.num_episodes = num_episodes
    
    def __len__(self) -> int:
        return self.num_episodes
    
    def __getitem__(self, idx: int) -> Dict:
        """获取一个episode"""
        return self.sampler.sample_episode()


def collate_fn(batch: List[Dict]) -> Dict:
    """标准批处理函数（支持模态缺失）"""
    batch_size = len(batch)
    
    # RGB批处理
    rgb_batch = []
    rgb_valid_indices = []
    for i, item in enumerate(batch):
        if item.get('rgb') is not None:
            rgb_batch.append(item['rgb'])
            rgb_valid_indices.append(i)
    
    if rgb_batch:
        rgb_batch = np.stack(rgb_batch, axis=0)  # [B, H, W, C]
    
    # 热成像批处理
    thermal_batch = []
    thermal_valid_indices = []
    for i, item in enumerate(batch):
        if item.get('thermal') is not None:
            thermal_batch.append(item['thermal'])
            thermal_valid_indices.append(i)
    
    if thermal_batch:
        thermal_batch = np.stack(thermal_batch, axis=0)
    
    # 音频批处理
    audio_batch = []
    audio_valid_indices = []
    for i, item in enumerate(batch):
        if item.get('audio') is not None:
            audio_batch.append(item['audio'])
            audio_valid_indices.append(i)
    
    if audio_batch:
        # 填充到相同长度
        max_len = max([len(a) for a in audio_batch])
        audio_batch_padded = np.zeros((len(audio_batch), max_len), dtype=np.float32)
        for i, audio in enumerate(audio_batch):
            audio_batch_padded[i, :len(audio)] = audio
        audio_batch = audio_batch_padded
    
    # 视角增强批处理
    views_batch = {'rgb': {}, 'thermal': {}, 'audio': {}}
    for modality in ['rgb', 'thermal', 'audio']:
        for view_key in ['view_0', 'view_1', 'view_2']:
            view_data = []
            for i, item in enumerate(batch):
                if item.get('views', {}).get(modality, {}).get(view_key) is not None:
                    view_data.append(item['views'][modality][view_key])
            
            if view_data:
                if modality in ['rgb', 'thermal']:
                    views_batch[modality][view_key] = np.stack(view_data, axis=0)
                else:  # audio
                    max_len = max([len(v) for v in view_data])
                    view_batch_padded = np.zeros((len(view_data), max_len), dtype=np.float32)
                    for i, v in enumerate(view_data):
                        view_batch_padded[i, :len(v)] = v
                    views_batch[modality][view_key] = view_batch_padded
    
    # 场景信息批处理
    scenes = [item.get('scene', {}) for item in batch]
    
    # 标签批处理
    labels = np.array([item['label'] for item in batch])
    
    # 物种名称
    species = [item['species'] for item in batch]
    
    return {
        'rgb': rgb_batch if rgb_batch else None,
        'thermal': thermal_batch if thermal_batch else None,
        'audio': audio_batch if audio_batch else None,
        'views': views_batch,
        'scenes': scenes,
        'labels': labels,
        'species': species,
        'rgb_valid_indices': rgb_valid_indices,
        'thermal_valid_indices': thermal_valid_indices,
        'audio_valid_indices': audio_valid_indices
    }


# 导入collate_fn以供外部使用
__all__ = ['DataLoader', 'EpisodeSampler', 'EpisodeDataset', 'collate_fn']

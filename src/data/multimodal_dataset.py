"""
多模态数据集类
支持WildBio-MMD野外生物体多模态数据集加载
"""

import os
import numpy as np
import cv2
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import pickle
import scipy.io.wavfile as wav


class MultimodalDataset:
    """多模态生物体数据集
    
    支持三种模态：
    - 可见光RGB：CLAH E/Canny/MSRCR三视角增强
    - 热成像：CLAH E/Sobel/Gamma三视角增强
    - 环境音频：STFT/MFCC/维纳滤波三视角处理
    
    兼容：
    - 50+物种
    - 10万+样本
    - 低质场景（噪声/遮挡/分辨率降低）
    """
    
    def __init__(
        self,
        dataset_path: str,
        modalities: List[str] = ["rgb", "thermal", "audio"],
        transform=None,
        is_train: bool = True
    ):
        """
        Args:
            dataset_path: 数据集根目录
            modalities: 启用的模态列表 ["rgb", "thermal", "audio"]
            transform: 可选的数据变换
            is_train: 是否为训练集
        """
        self.dataset_path = Path(dataset_path)
        self.modalities = modalities
        self.transform = transform
        self.is_train = is_train
        
        # 加载数据集元数据
        self.samples = self._load_dataset_metadata()
        
        # 场景适配参数（Edge-SAD）
        self.scene_params = self._init_scene_parameters()
    
    def _load_dataset_metadata(self) -> List[Dict]:
        """加载数据集元数据"""
        metadata_path = self.dataset_path / "metadata.pkl"
        
        if not metadata_path.exists():
            # 如果元数据不存在，扫描数据集目录生成
            return self._scan_dataset()
        
        with open(metadata_path, 'rb') as f:
            samples = pickle.load(f)
        return samples
    
    def _scan_dataset(self) -> List[Dict]:
        """扫描数据集目录生成元数据"""
        samples = []
        
        # 扫描每个物种目录
        species_dirs = sorted([d for d in self.dataset_path.iterdir() if d.is_dir()])
        
        for species_dir in species_dirs:
            species_name = species_dir.name
            
            # 扫描该物种的样本
            for modality in self.modalities:
                modality_dir = species_dir / modality
                if not modality_dir.exists():
                    continue
                
                # 找描该模态的所有样本
                sample_files = sorted(list(modality_dir.glob("*.png")) + 
                                sorted(list(modality_dir.glob("*.jpg")) +
                                sorted(list(modality_dir.glob("*.wav")))
                
                for sample_file in sample_files:
                    sample_id = sample_file.stem
                    
                    # 检查是否所有模态都存在
                    all_modalities_exist = True
                    for mod in self.modalities:
                        mod_file = species_dir / mod / f"{sample_id}{self._get_extension(mod)}"
                        if not mod_file.exists():
                            all_modalities_exist = False
                            break
                    
                    if all_modalities_exist:
                        samples.append({
                            'species': species_name,
                            'sample_id': sample_id,
                            'rgb_path': str(species_dir / "rgb" / f"{sample_id}.png"),
                            'thermal_path': str(species_dir / "thermal" / f"{sample_id}.png"),
                            'audio_path': str(species_dir / "audio" / f"{sample_id}.wav"),
                            'label': self._species_to_label(species_name)
                        })
        
        # 保存元数据
        metadata_path = self.dataset_path / "metadata.pkl"
        os.makedirs(metadata_path.parent, exist_ok=True)
        with open(metadata_path, 'wb') as f:
            pickle.dump(samples, f)
        
        return samples
    
    def _get_extension(self, modality: str) -> str:
        """获取模态对应的文件扩展名"""
        extensions = {
            'rgb': '.png',
            'thermal': '.png', 
            'audio': '.wav'
        }
        return extensions.get(modality, '.png')
    
    def _species_to_label(self, species_name: str) -> int:
        """将物种名称转换为标签（简单哈希）"""
        return hash(species_name) % 1000  # 支持1000个物种
    
    def _init_scene_parameters(self) -> Dict:
        """初始化场景自适应参数（Edge-SAD）"""
        return {
            'rgb_brightness': {'daylight': [100, 200], 'cloudy': [50, 100], 'night': [0, 50]},
            'thermal_temp_diff': {'high': [15, 30], 'medium': [5, 15], 'low': [0, 5]},
            'audio_snr': {'good': [20, 40], 'medium': [10, 20], 'poor': [0, 10]}
        }
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict:
        """获取单个样本
        
        Returns:
            dict: {
                'species': 物种名称,
                'label': 标签,
                'rgb': RGB图像张量,
                'thermal': 热成像张量,
                'audio': 音频张量,
                'views': 各模态的三视角增强数据,
                'scene': 场景信息（Edge-SAD）
            }
        """
        sample = self.samples[idx]
        
        # 加载各模态数据
        data = {
            'species': sample['species'],
            'label': sample['label'],
            'rgb': None,
            'thermal': None,
            'audio': None,
            'views': {},
            'scene': self._detect_scene(sample)
        }
        
        # 加载RGB图像
        if 'rgb' in self.modalities:
            data['rgb'] = self._load_image(sample['rgb_path'])
        
        # 加载热成像
        if 'thermal' in self.modalities:
            data['thermal'] = self._load_image(sample['thermal_path'])
        
        # 加载音频
        if 'audio' in self.modalities:
            data['audio'] = self._load_audio(sample['audio_path'])
        
        # 应用视角增强
        data['views'] = self._enhance_views(data)
        
        # 应用数据变换
        if self.transform:
            data = self.transform(data)
        
        return data
    
    def _load_image(self, image_path: str) -> np.ndarray:
        """加载图像并预处理"""
        img = cv2.imread(image_path, cv2.IMREAD_COLOR)
        
        if img is None:
            raise ValueError(f"无法加载图像: {image_path}")
        
        # 调整大小到224x224
        img = cv2.resize(img, (224, 224))
        
        # 归一化到[0, 1]
        img = img.astype(np.float32) / 255.0
        
        # BGR转RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        return img
    
    def _load_audio(self, audio_path: str) -> np.ndarray:
        """加载音频并预处理"""
        # 读取WAV文件
        sample_rate, audio_data = wav.read(audio_path)
        
        # 重采样到16kHz
        if sample_rate != 16000:
            from scipy import signal
            num_samples = int(len(audio_data) * 16000 / sample_rate)
            audio_data = signal.resample(audio_data, num_samples)
        
        # 截取前3秒（48000样本点）
        audio_data = audio_data[:48000]
        
        # 归一化
        audio_data = audio_data.astype(np.float32)
        audio_data = audio_data / np.max(np.abs(audio_data) + 1e-6)
        
        return audio_data
    
    def _detect_scene(self, sample: Dict) -> Dict:
        """场景自适应判断（Edge-SAD）
        
        基于数据质化特征自动判断场景：
        - 白天/阴天/夜间/高噪声/低温差
        
        计算场景适配系数α_v
        """
        scene_info = {
            'rgb_brightness': 0,
            'thermal_temp_diff': 0,
            'audio_snr': 0,
            'scene_type': 'unknown',
            'alpha_rgb': 0.5,
            'alpha_thermal': 0.5,
            'alpha_audio': 0.5
        }
        
        # RGB亮度分析
        if 'rgb' in self.modalities and sample['rgb_path']:
            img = cv2.imread(sample['rgb_path'], cv2.IMREAD_GRAYSCALE)
            if img is not None:
                scene_info['rgb_brightness'] = float(np.mean(img))
                
                # 判断场景
                if scene_info['rgb_brightness'] > 150:
                    scene_info['scene_type'] = 'daylight'
                    scene_info['alpha_rgb'] = 0.8
                elif scene_info['rgb_brightness'] > 80:
                    scene_info['scene_type'] = 'cloudy'
                    scene_info['alpha_rgb'] = 0.6
                else:
                    scene_info['scene_type'] = 'night'
                    scene_info['alpha_rgb'] = 0.3
                    scene_info['alpha_thermal'] = 0.7  # 夜间提升热成像权重
        
        # 热成像温差分析
        if 'thermal' in self.modalities and sample['thermal_path']:
            img = cv2.imread(sample['thermal_path'], cv2.IMREAD_GRAYSCALE)
            if img is not None:
                temp_diff = float(np.max(img) - np.min(img))
                scene_info['thermal_temp_diff'] = temp_diff
                
                # 调整热成像权重
                if temp_diff > 20:
                    scene_info['alpha_thermal'] = 0.8
                elif temp_diff > 10:
                    scene_info['alpha_thermal'] = 0.6
                else:
                    scene_info['alpha_thermal'] = 0.4
        
        # 音频信噪比分析（简化版）
        if 'audio' in self.modalities and sample['audio_path']:
            _, audio_data = wav.read(sample['audio_path'])
            if audio_data is not None:
                # 估算信噪比（信号功率/噪声功率）
                signal_power = np.mean(audio_data ** 2)
                noise_estimate = np.var(audio_data[-1000:])  # 估算尾部噪声
                snr = 10 * np.log10(signal_power / (noise_estimate + 1e-10))
                scene_info['audio_snr'] = snr
                
                # 调整音频权重
                if snr > 25:
                    scene_info['alpha_audio'] = 0.7
                elif snr > 15:
                    scene_info['alpha_audio'] = 0.5
                else:
                    scene_info['alpha_audio'] = 0.3
        
        # 确保权重和为1
        total_alpha = (scene_info['alpha_rgb'] + 
                       scene_info['alpha_thermal'] + 
                       scene_info['alpha_audio'])
        if total_alpha > 0:
            scene_info['alpha_rgb'] /= total_alpha
            scene_info['alpha_thermal'] /= total_alpha
            scene_info['alpha_audio'] /= total_alpha
        
        return scene_info


def collate_fn(batch: List[Dict]) -> Dict:
    """批处理函数
    
    将样本列表批处理，支持模态缺失（1-2模态缺失）
    """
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
            valid_indices = []
            for i, item in enumerate(batch):
                if item.get('views', {}).get(modality, {}).get(view_key) is not None:
                    view_data.append(item['views'][modality][view_key])
                    valid_indices.append(i)
            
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

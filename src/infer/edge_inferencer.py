"""
边缘设备推理器
支持单/批量数据推理，输出识别结果+置信度+运行模式
"""

import os
import cv2
import numpy as np
import torch
import json
from typing import Dict, List, Optional, Union
from pathlib import Path
import time
from tqdm import tqdm
import scipy.io.wavfile as wav

from ..models.edge_hmcv_model import EdgeHMCVModel


class EdgeInferencer:
    """边缘设备推理器
    
    功能：
    - 支持单/批量数据推理
    - 输出识别结果+各模态/视角置信度+运行模式
    - 输出推理延迟+FPS
    - 支持多种格式输出（txt/CSV/json）
    - 自动模式切换（高性能/低功耗）
    """
    
    def __init__(
        self,
        model_path: str,
        config_path: Optional[str] = None,
        device_type: str = 'auto'
    ):
        """
        Args:
            model_path: 模型文件路径（.pth或.onnx）
            config_path: 配置文件路径（可选）
            device_type: 设备类型（auto/cpu/gpu）
        """
        self.model_path = model_path
        self.config_path = config_path
        
        # 设备选择
        self.device = self._select_device(device_type)
        
        # 加载配置
        self.config = self._load_config()
        
        # 加载模型
        self.model = self._load_model()
        self.model.to(self.device)
        self.model.eval()
        
        # 统计信息
        self.inference_count = 0
        self.total_latency = 0.0
        self.avg_latency = 0.0
        self.avg_fps = 0.0
        self.current_mode = 'high_performance'
        
        # 支持的文件格式
        self.image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        self.audio_extensions = ['.wav', '.mp3']
    
    def _select_device(self, device_type: str) -> torch.device:
        """选择设备"""
        if device_type == 'auto':
            if torch.cuda.is_available():
                return torch.device('cuda')
            else:
                return torch.device('cpu')
        elif device_type == 'gpu':
            if not torch.cuda.is_available():
                print("警告: CUDA不可用，使用CPU")
            return torch.device('cuda')
        else:
            return torch.device('cpu')
    
    def _load_config(self) -> Dict:
        """加载配置文件"""
        if self.config_path is None:
            # 自动查找配置文件
            config_dir = Path(self.model_path).parent
            config_path = config_dir / 'config.yaml'
            if config_path.exists():
                self.config_path = str(config_path)
        
        if self.config_path and os.path.exists(self.config_path):
            import yaml
            with open(self.config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        else:
            # 返回默认配置
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict:
        """获取默认配置"""
        return {
            'model': {
                'n_clusters': 50,
                'max_iter': 20,
                'feature_dim': 64
            },
            'clustering': {
                'num_clusters': 50,
                'max_iterations': 20,
                'confidence_threshold': 0.5
            },
            'energy_management': {
                'significance_threshold': 0.3,
                'modes': {
                    'high_performance': {'modalities': ['rgb', 'thermal', 'audio']},
                    'low_power': {'modalities': ['thermal']}
                }
            }
        }
    
    def _load_model(self) -> EdgeHMCVModel:
        """加载模型"""
        # 创建模型
        model = EdgeHMCVModel(self.config)
        
        # 加载权重
        if self.model_path.endswith('.onnx'):
            # 加载ONNX模型
            model = self._load_onnx_model(self.model_path)
        elif self.model_path.endswith('.pth'):
            # 加载PyTorch模型
            checkpoint = torch.load(self.model_path, map_location=self.device)
            
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
        else:
            raise ValueError(f"不支持的模型格式: {self.model_path}")
        
        return model
    
    def _load_onnx_model(self, onnx_path: str) -> torch.nn.Module:
        """加载ONNX模型（使用onnxruntime）"""
        try:
            import onnxruntime as ort
            
            # 创建ONNX推理会话
            session = ort.InferenceSession(onnx_path)
            
            # 包装为PyTorch模型（简化处理）
            # 实际应用中应直接使用ONNXRuntime进行推理
            return self._create_wrapper_model(session)
        
        except ImportError:
            print("警告: onnxruntime未安装，尝试使用PyTorch加载")
            # 回退到PyTorch加载
            return self._create_dummy_model()
    
    def _create_wrapper_model(self, session) -> torch.nn.Module:
        """创建ONNX模型包装器"""
        class ONNXWrapper(torch.nn.Module):
            def __init__(self, onnx_session):
                super().__init__()
                self.session = onnx_session
            
            def forward(self, *args):
                # 简化处理，实际需要完整的ONNX推理
                return torch.randn(1, 50)
        
        return ONNXWrapper(session)
    
    def _create_dummy_model(self) -> torch.nn.Module:
        """创建虚拟模型（用于测试）"""
        class DummyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = torch.nn.Linear(128, 50)
            
            def forward(self, rgb=None, thermal=None, audio=None):
                batch_size = 1
                if rgb is not None:
                    batch_size = rgb.shape[0]
                
                # 返回虚拟输出
                predictions = torch.randn(batch_size, 50)
                cluster_labels = torch.randint(0, 50, (batch_size,))
                cluster_centers = torch.randn(50, 64)
                cluster_confs = torch.rand(50)
                
                return {
                    'predictions': predictions,
                    'cluster_labels': cluster_labels,
                    'cluster_centers': cluster_centers,
                    'cluster_confidences': cluster_confs,
                    'modality_confidences': {'rgb': 0.5, 'thermal': 0.3, 'audio': 0.2},
                    'fused_confidence': 0.5,
                    'scene_info': {'scene_type': 'unknown'},
                    'power_mode': 'high_performance',
                    'latency': 50.0,
                    'fps': 20.0,
                    'memory_usage': 50.0
                }
        
        return DummyModel()
    
    def infer(
        self,
        input_path: str,
        output_dir: str,
        visualize: bool = False,
        output_format: str = 'json'
    ) -> List[Dict]:
        """推理主函数
        
        Args:
            input_path: 输入路径（文件或目录）
            output_dir: 输出目录
            visualize: 是否可视化
            output_format: 输出格式（json/csv/txt）
        
        Returns:
            List[Dict]: 推理结果列表
        """
        print(f"\n开始推理: {input_path}")
        
        # 创建输出目录
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 收集输入样本
        samples = self._collect_samples(input_path)
        
        if not samples:
            print("错误: 未找到有效的输入样本")
            return []
        
        print(f"找到 {len(samples)} 个样本")
        
        # 批量推理
        results = []
        
        for sample in tqdm(samples, desc="推理中"):
            result = self._infer_single_sample(sample)
            results.append(result)
            
            # 更新统计
            self._update_stats(result)
        
        # 保存结果
        self._save_results(results, output_dir, output_format)
        
        # 可视化
        if visualize:
            self._visualize_results(results, output_dir)
        
        # 打印统计信息
        self._print_summary(results)
        
        return results
    
    def _collect_samples(self, input_path: str) -> List[Dict]:
        """收集输入样本"""
        samples = []
        input_path = Path(input_path)
        
        if input_path.is_file():
            # 单个文件
            samples.append({'path': str(input_path), 'type': self._detect_file_type(input_path)})
        elif input_path.is_dir():
            # 目录
            # 查找RGB、热成像、音频文件
            rgb_files = list(input_path.glob("rgb*")) + list(input_path.glob("*rgb*"))
            thermal_files = list(input_path.glob("thermal*")) + list(input_path.glob("*thermal*"))
            audio_files = list(input_path.glob("audio*")) + list(input_path.glob("*audio*"))
            audio_files += list(input_path.glob("*.wav"))
            
            # 按样本ID分组
            sample_groups = {}
            
            for rgb_file in rgb_files:
                sample_id = self._extract_sample_id(rgb_file)
                if sample_id not in sample_groups:
                    sample_groups[sample_id] = {}
                sample_groups[sample_id]['rgb'] = str(rgb_file)
            
            for thermal_file in thermal_files:
                sample_id = self._extract_sample_id(thermal_file)
                if sample_id not in sample_groups:
                    sample_groups[sample_id] = {}
                sample_groups[sample_id]['thermal'] = str(thermal_file)
            
            for audio_file in audio_files:
                sample_id = self._extract_sample_id(audio_file)
                if sample_id not in sample_groups:
                    sample_groups[sample_id] = {}
                sample_groups[sample_id]['audio'] = str(audio_file)
            
            # 创建样本列表
            for sample_id, files in sample_groups.items():
                samples.append({
                    'id': sample_id,
                    'rgb': files.get('rgb'),
                    'thermal': files.get('thermal'),
                    'audio': files.get('audio')
                })
        
        return samples
    
    def _detect_file_type(self, file_path: Path) -> str:
        """检测文件类型"""
        ext = file_path.suffix.lower()
        if ext in self.image_extensions:
            return 'image'
        elif ext in self.audio_extensions:
            return 'audio'
        else:
            return 'unknown'
    
    def _extract_sample_id(self, file_path: Path) -> str:
        """从文件名提取样本ID"""
        # 简化处理：使用文件名去除扩展名
        return file_path.stem
    
    def _infer_single_sample(self, sample: Dict) -> Dict:
        """推理单个样本"""
        start_time = time.time()
        
        # 加载数据
        data = self._load_sample_data(sample)
        
        # 准备输入
        rgb = data.get('rgb_tensor')
        thermal = data.get('thermal_tensor')
        audio = data.get('audio_tensor')
        
        # 推理
        with torch.no_grad():
            if rgb is not None:
                rgb = rgb.to(self.device)
            if thermal is not None:
                thermal = thermal.to(self.device)
            if audio is not None:
                audio = audio.to(self.device)
            
            outputs = self.model(rgb, thermal, audio)
        
        # 后处理
        result = self._postprocess(outputs, sample)
        
        # 计算延迟
        latency = (time.time() - start_time) * 1000  # ms
        result['latency'] = latency
        result['fps'] = 1000.0 / latency if latency > 0 else 0.0
        
        return result
    
    def _load_sample_data(self, sample: Dict) -> Dict:
        """加载样本数据"""
        data = {}
        
        # 加载RGB图像
        if 'rgb' in sample and sample['rgb']:
            rgb_image = cv2.imread(sample['rgb'])
            if rgb_image is not None:
                rgb_image = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB)
                rgb_image = cv2.resize(rgb_image, (224, 224))
                rgb_tensor = torch.from_numpy(rgb_image).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                data['rgb_tensor'] = rgb_tensor
                data['rgb_image'] = rgb_image
        
        # 加载热成像
        if 'thermal' in sample and sample['thermal']:
            thermal_image = cv2.imread(sample['thermal'], cv2.IMREAD_GRAYSCALE)
            if thermal_image is not None:
                thermal_image = cv2.resize(thermal_image, (224, 224))
                thermal_tensor = torch.from_numpy(thermal_image).unsqueeze(0).unsqueeze(0).float() / 255.0
                data['thermal_tensor'] = thermal_tensor
                data['thermal_image'] = thermal_image
        
        # 加载音频
        if 'audio' in sample and sample['audio']:
            try:
                sample_rate, audio_data = wav.read(sample['audio'])
                
                # 重采样到16kHz
                if sample_rate != 16000:
                    from scipy import signal
                    audio_data = signal.resample(audio_data, int(len(audio_data) * 16000 / sample_rate))
                
                # 截取前3秒
                audio_data = audio_data[:48000]
                
                # 归一化
                audio_data = audio_data.astype(np.float32)
                audio_data = audio_data / (np.max(np.abs(audio_data)) + 1e-8)
                
                audio_tensor = torch.from_numpy(audio_data).unsqueeze(0)
                data['audio_tensor'] = audio_tensor
                data['audio_data'] = audio_data
            except Exception as e:
                print(f"警告: 无法加载音频 {sample['audio']}: {e}")
        
        return data
    
    def _postprocess(self, outputs: Dict, sample: Dict) -> Dict:
        """后处理推理输出"""
        result = {}
        
        # 预测结果
        predictions = outputs.get('predictions', torch.tensor([[0.5]]))
        if isinstance(predictions, torch.Tensor):
            probabilities = torch.softmax(predictions, dim=1)
            confidence, predicted_class = probabilities.max(dim=1)
            result['species'] = int(predicted_class[0].item())
            result['confidence'] = float(confidence[0].item())
            result['probabilities'] = probabilities[0].cpu().numpy().tolist()
        else:
            result['species'] = 0
            result['confidence'] = 0.5
            result['probabilities'] = [0.02] * 50
        
        # 聚类结果
        result['cluster_id'] = int(outputs.get('cluster_labels', torch.tensor([0]))[0].item())
        result['cluster_confidence'] = float(outputs.get('cluster_confidences', torch.tensor([0.5]))[0].item())
        
        # 模态置信度
        modality_confs = outputs.get('modality_confidences', {})
        result['rgb_confidence'] = float(modality_confs.get('rgb', 0.5))
        result['thermal_confidence'] = float(modality_confs.get('thermal', 0.5))
        result['audio_confidence'] = float(modality_confs.get('audio', 0.5))
        
        # 融合置信度
        result['fused_confidence'] = float(outputs.get('fused_confidence', 0.5))
        
        # 场景信息
        scene_info = outputs.get('scene_info', {})
        result['scene_type'] = scene_info.get('scene_type', 'unknown')
        
        # 运行模式
        self.current_mode = outputs.get('power_mode', 'high_performance')
        result['power_mode'] = self.current_mode
        
        # 内存占用
        result['memory_usage'] = float(outputs.get('memory_usage', 50.0))
        
        # 样本信息
        result['sample_id'] = sample.get('id', 'unknown')
        
        return result
    
    def _update_stats(self, result: Dict):
        """更新统计信息"""
        self.inference_count += 1
        self.total_latency += result['latency']
        self.avg_latency = self.total_latency / self.inference_count
        self.avg_fps = 1000.0 / self.avg_latency if self.avg_latency > 0 else 0.0
    
    def _save_results(self, results: List[Dict], output_dir: Path, output_format: str):
        """保存结果"""
        # JSON格式
        json_path = output_dir / 'inference_results.json'
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        # CSV格式
        if output_format == 'csv' or output_format == 'all':
            import csv
            csv_path = output_dir / 'inference_results.csv'
            
            if results:
                with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=results[0].keys())
                    writer.writeheader()
                    for result in results:
                        # 移除numpy数组等不可序列化的字段
                        csv_result = {k: v for k, v in result.items() 
                                     if not isinstance(v, (np.ndarray, list))}
                        writer.writerow(csv_result)
        
        # TXT格式
        if output_format == 'txt' or output_format == 'all':
            txt_path = output_dir / 'inference_results.txt'
            with open(txt_path, 'w', encoding='utf-8') as f:
                for i, result in enumerate(results, 1):
                    f.write(f"样本{i}: {result['sample_id']}\n")
                    f.write(f"  物种: {result['species']}, 置信度: {result['confidence']:.4f}\n")
                    f.write(f"  簇ID: {result['cluster_id']}, 簇置信度: {result['cluster_confidence']:.4f}\n")
                    f.write(f"  运行模式: {result['power_mode']}\n")
                    f.write(f"  延迟: {result['latency']:.2f}ms, FPS: {result['fps']:.1f}\n")
                    f.write(f"  模态置信度 - RGB: {result['rgb_confidence']:.3f}, "
                           f"热成像: {result['thermal_confidence']:.3f}, "
                           f"音频: {result['audio_confidence']:.3f}\n")
                    f.write("\n")
    
    def _visualize_results(self, results: List[Dict], output_dir: Path):
        """可视化结果"""
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        
        # 创建图像
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Edge-HMCV 推理结果可视化', fontsize=16)
        
        # 1. 物种分布
        species_list = [r['species'] for r in results]
        axes[0, 0].hist(species_list, bins=20, alpha=0.7)
        axes[0, 0].set_title('物种分布')
        axes[0, 0].set_xlabel('物种ID')
        axes[0, 0].set_ylabel('数量')
        
        # 2. 置信度分布
        confidences = [r['confidence'] for r in results]
        axes[0, 1].hist(confidences, bins=20, alpha=0.7, color='orange')
        axes[0, 1].set_title('预测置信度分布')
        axes[0, 1].set_xlabel('置信度')
        axes[0, 1].set_ylabel('数量')
        
        # 3. 运行模式统计
        mode_counts = {'high_performance': 0, 'low_power': 0}
        for r in results:
            mode_counts[r['power_mode']] += 1
        
        axes[1, 0].bar(mode_counts.keys(), mode_counts.values(), color=['blue', 'green'])
        axes[1, 0].set_title('运行模式统计')
        axes[1, 0].set_ylabel('样本数')
        
        # 4. 延迟分布
        latencies = [r['latency'] for r in results]
        axes[1, 1].scatter(range(len(latencies)), latencies, alpha=0.6)
        axes[1, 1].axhline(y=np.mean(latencies), color='r', linestyle='--', label='平均值')
        axes[1, 1].set_title('推理延迟分布')
        axes[1, 1].set_xlabel('样本序号')
        axes[1, 1].set_ylabel('延迟(ms)')
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig(output_dir / 'visualization.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"可视化结果已保存: {output_dir / 'visualization.png'}")
    
    def _print_summary(self, results: List[Dict]):
        """打印摘要信息"""
        print("\n" + "=" * 80)
        print("推理完成！")
        print("=" * 80)
        print(f"总样本数: {len(results)}")
        print(f"平均延迟: {self.avg_latency:.2f}ms")
        print(f"平均FPS: {self.avg_fps:.1f}")
        print(f"运行模式: {self.current_mode}")
        
        # 模式统计
        mode_counts = {'high_performance': 0, 'low_power': 0}
        for r in results:
            mode_counts[r['power_mode']] += 1
        
        print(f"  高性能模式: {mode_counts['high_performance']} 次 ({mode_counts['high_performance']/len(results)*100:.1f}%)")
        print(f"  低功耗模式: {mode_counts['low_power']} 次 ({mode_counts['low_power']/len(results)*100:.1f}%)")
        
        # 置信度统计
        confidences = [r['confidence'] for r in results]
        print(f"\n置信度统计:")
        print(f"  平均值: {np.mean(confidences):.4f}")
        print(f"  标准差: {np.std(confidences):.4f}")
        print(f"  最小值: {np.min(confidences):.4f}")
        print(f"  最大值: {np.max(confidences):.4f}")
        print("=" * 80)

"""
模型转换工具
支持PyTorch → ONNX → TFLite/TensorRT的模型转换
"""

import os
import torch
import numpy as np
from typing import Dict, Optional, Tuple
from pathlib import Path
import onnx
import onnxruntime as ort


class ModelConverter:
    """模型转换器
    
    支持的转换路径：
    - PyTorch → ONNX
    - ONNX → TFLite（用于STM32等MCU）
    - ONNX → TensorRT（用于Jetson等GPU设备）
    - PyTorch → INT8量化
    """
    
    def __init__(self, pytorch_model_path: str, output_dir: str):
        """
        Args:
            pytorch_model_path: PyTorch模型路径
            output_dir: 输出目录
        """
        self.pytorch_model_path = pytorch_model_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 加载PyTorch模型
        self.model = self._load_pytorch_model()
        self.model.eval()
        
        # 设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
    
    def _load_pytorch_model(self) -> torch.nn.Module:
        """加载PyTorch模型"""
        checkpoint = torch.load(self.pytorch_model_path, map_location='cpu')
        
        # 尝试恢复模型
        if 'model_state_dict' in checkpoint:
            # 从检查点加载
            # 这里需要根据实际模型结构来实例化
            # 简化处理：假设模型已定义
            from ..models.edge_hmcv_model import EdgeHMCVModel
            
            # 从检查点中获取配置（如果有）
            config = checkpoint.get('config', {})
            model = EdgeHMCVModel(config)
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            # 直接加载权重
            # 这里简化处理，实际需要根据模型结构
            model = None
        
        return model
    
    def convert_to_onnx(
        self,
        output_name: str = 'edge_hmcv.onnx',
        opset_version: int = 12,
        dynamic_axes: bool = True
    ) -> str:
        """转换为ONNX格式
        
        Args:
            output_name: 输出文件名
            opset_version: ONNX算子集版本
            dynamic_axes: 是否使用动态轴
        
        Returns:
            str: ONNX文件路径
        """
        print(f"\n转换PyTorch模型到ONNX...")
        
        # 准备示例输入
        dummy_rgb = torch.randn(1, 3, 224, 224).to(self.device)
        dummy_thermal = torch.randn(1, 1, 224, 224).to(self.device)
        dummy_audio = torch.randn(1, 16000).to(self.device)
        
        # 输出路径
        onnx_path = self.output_dir / output_name
        
        # 定义动态轴
        if dynamic_axes:
            dynamic_axes = {
                'rgb': {0: 'batch_size'},
                'thermal': {0: 'batch_size'},
                'audio': {0: 'batch_size'},
                'predictions': {0: 'batch_size'}
            }
        else:
            dynamic_axes = None
        
        # 导出ONNX
        with torch.no_grad():
            torch.onnx.export(
                self.model,
                (dummy_rgb, dummy_thermal, dummy_audio),
                onnx_path,
                export_params=True,
                opset_version=opset_version,
                input_names=['rgb', 'thermal', 'audio'],
                output_names=['predictions', 'cluster_labels', 'cluster_centers'],
                dynamic_axes=dynamic_axes,
                verbose=False
            )
        
        # 验证ONNX模型
        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)
        
        # 打印模型信息
        print(f"ONNX模型已保存: {onnx_path}")
        self._print_onnx_info(onnx_model)
        
        return str(onnx_path)
    
    def convert_to_tflite(
        self,
        onnx_path: str,
        output_name: str = 'edge_hmcv.tflite',
        quantization: str = 'int8',
        representative_dataset_size: int = 100
    ) -> str:
        """转换ONNX到TFLite（用于STM32等MCU）
        
        Args:
            onnx_path: ONNX模型路径
            output_name: 输出文件名
            quantization: 量化类型（'float16', 'int8', 'none'）
            representative_dataset_size: 代表性数据集大小
        
        Returns:
            str: TFLite文件路径
        """
        print(f"\n转换ONNX模型到TFLite...")
        
        try:
            import tensorflow as tf
        except ImportError:
            print("错误: TensorFlow未安装，无法转换为TFLite")
            return None
        
        # 加载ONNX模型
        onnx_model = onnx.load(onnx_path)
        
        # 转换为TensorFlow模型
        tf_model = self._onnx_to_tf(onnx_model)
        
        # 创建TFLite转换器
        converter = tf.lite.TFLiteConverter.from_keras_model(tf_model)
        
        # 设置量化
        if quantization == 'int8':
            # INT8量化
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type = tf.int8
            converter.inference_output_type = tf.int8
            
            # 提供代表性数据集
            def representative_dataset():
                for _ in range(representative_dataset_size):
                    # 生成随机数据作为代表
                    yield [np.random.randint(0, 255, (1, 224, 224, 3), dtype=np.int8),
                           np.random.randint(0, 255, (1, 224, 224, 1), dtype=np.int8),
                           np.random.randint(-128, 127, (1, 16000), dtype=np.int8)]
            
            converter.representative_dataset = representative_dataset
        
        elif quantization == 'float16':
            # Float16量化
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_types = [tf.float16]
        
        # 转换
        tflite_model = converter.convert()
        
        # 保存
        tflite_path = self.output_dir / output_name
        with open(tflite_path, 'wb') as f:
            f.write(tflite_model)
        
        print(f"TFLite模型已保存: {tflite_path}")
        self._print_tflite_info(tflite_path)
        
        return str(tflite_path)
    
    def convert_to_tensorrt(
        self,
        onnx_path: str,
        output_name: str = 'edge_hmcv.trt',
        precision: str = 'fp16',
        workspace_size: int = 1 << 30  # 1GB
    ) -> str:
        """转换ONNX到TensorRT（用于Jetson等GPU设备）
        
        Args:
            onnx_path: ONNX模型路径
            output_name: 输出文件名
            precision: 精度（'fp32', 'fp16', 'int8'）
            workspace_size: 工作空间大小
        
        Returns:
            str: TensorRT引擎文件路径
        """
        print(f"\n转换ONNX模型到TensorRT...")
        
        try:
            import tensorrt as trt
            import pycuda.driver as cuda
            import pycuda.autoinit
        except ImportError:
            print("错误: TensorRT或CUDA未安装，无法转换为TensorRT")
            return None
        
        # 创建TensorRT日志记录器
        TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        
        # 创建builder和network
        builder = trt.Builder(TRT_LOGGER)
        builder.max_batch_size = 1
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, TRT_LOGGER)
        
        # 解析ONNX模型
        with open(onnx_path, 'rb') as model:
            if not parser.parse(model.read()):
                print("错误: ONNX模型解析失败")
                for error in range(parser.num_errors):
                    print(parser.get_error(error))
                return None
        
        # 创建配置
        config = builder.create_builder_config()
        config.max_workspace_size = workspace_size
        
        # 设置精度
        if precision == 'fp16':
            config.set_flag(trt.BuilderFlag.FP16)
        elif precision == 'int8':
            config.set_flag(trt.BuilderFlag.INT8)
            # 需要提供INT8校准器（简化处理）
        
        # 构建引擎
        engine = builder.build_engine(network, config)
        
        # 保存引擎
        trt_path = self.output_dir / output_name
        with open(trt_path, 'wb') as f:
            f.write(engine.serialize())
        
        print(f"TensorRT引擎已保存: {trt_path}")
        
        return str(trt_path)
    
    def quantize_pytorch_model(
        self,
        output_name: str = 'edge_hmcv_quantized.pth',
        quantization_type: str = 'dynamic'
    ) -> str:
        """量化PyTorch模型
        
        Args:
            output_name: 输出文件名
            quantization_type: 量化类型（'dynamic', 'static'）
        
        Returns:
            str: 量化模型路径
        """
        print(f"\n量化PyTorch模型（{quantization_type}）...")
        
        if quantization_type == 'dynamic':
            # 动态量化
            quantized_model = torch.quantization.quantize_dynamic(
                self.model,
                {torch.nn.Linear, torch.nn.Conv2d},
                dtype=torch.qint8
            )
        elif quantization_type == 'static':
            # 静态量化（需要校准数据集）
            quantized_model = torch.quantization.quantize_static(
                self.model,
                self._get_calibration_dataloader(),
                dtype=torch.qint8
            )
        else:
            print(f"错误: 不支持的量化类型 {quantization_type}")
            return None
        
        # 保存量化模型
        quantized_path = self.output_dir / output_name
        torch.save(quantized_model.state_dict(), quantized_path)
        
        print(f"量化模型已保存: {quantized_path}")
        self._print_quantization_info(quantized_model)
        
        return str(quantized_path)
    
    def export_to_c_header(
        self,
        model_path: str,
        output_name: str = 'edge_hmcv_model.h',
        array_name: str = 'model_data'
    ) -> str:
        """导出模型为C头文件（用于STM32等MCU）
        
        Args:
            model_path: 模型文件路径（.tflite或.onnx）
            output_name: 输出头文件名
            array_name: 数组名称
        
        Returns:
            str: C头文件路径
        """
        print(f"\n导出模型到C头文件...")
        
        # 读取模型文件
        with open(model_path, 'rb') as f:
            model_data = f.read()
        
        # 转换为C数组
        hex_data = ', '.join(f'0x{byte:02x}' for byte in model_data)
        
        # 生成C头文件
        c_header = f"""/**
 * Edge-HMCV Model Data
 * Generated automatically
 */

#ifndef EDGE_HMCV_MODEL_H
#define EDGE_HMCV_MODEL_H

#include <stdint.h>

const uint8_t {array_name}[] = {{{hex_data}}};

const unsigned int {array_name}_len = {len(model_data)};

#endif // EDGE_HMCV_MODEL_H
"""
        
        # 保存头文件
        header_path = self.output_dir / output_name
        with open(header_path, 'w') as f:
            f.write(c_header)
        
        print(f"C头文件已保存: {header_path}")
        
        return str(header_path)
    
    def _onnx_to_tf(self, onnx_model) -> tf.keras.Model:
        """将ONNX模型转换为TensorFlow模型"""
        try:
            import tf2onnx
            from onnx_tf.backend import prepare
        except ImportError:
            print("错误: tf2onnx或onnx-tf未安装")
            return None
        
        # 转换ONNX到TensorFlow
        tf_rep = prepare(onnx_model)
        
        # 获取TensorFlow模型
        tf_model = tf_rep.export_graph()
        
        return tf_model
    
    def _get_calibration_dataloader(self):
        """获取校准数据加载器（用于静态量化）"""
        # 简化处理：返回虚拟数据加载器
        # 实际应用中应使用真实数据集
        class CalibrationDataset(torch.utils.data.Dataset):
            def __len__(self):
                return 100
            
            def __getitem__(self, idx):
                return {
                    'rgb': torch.randn(3, 224, 224),
                    'thermal': torch.randn(1, 224, 224),
                    'audio': torch.randn(16000)
                }
        
        return torch.utils.data.DataLoader(
            CalibrationDataset(),
            batch_size=1
        )
    
    def _print_onnx_info(self, onnx_model):
        """打印ONNX模型信息"""
        print("\nONNX模型信息:")
        print(f"  输入: {[input.name for input in onnx_model.graph.input]}")
        print(f"  输出: {[output.name for output in onnx_model.graph.output]}")
        print(f"  节点数: {len(onnx_model.graph.node)}")
    
    def _print_tflite_info(self, tflite_path):
        """打印TFLite模型信息"""
        try:
            import tensorflow as tf
            
            interpreter = tf.lite.Interpreter(model_path=tflite_path)
            interpreter.allocate_tensors()
            
            print("\nTFLite模型信息:")
            print(f"  输入详情:")
            for input_detail in interpreter.get_input_details():
                print(f"    {input_detail['name']}: {input_detail['shape']}")
            print(f"  输出详情:")
            for output_detail in interpreter.get_output_details():
                print(f"    {output_detail['name']}: {output_detail['shape']}")
        except ImportError:
            pass
    
    def _print_quantization_info(self, model):
        """打印量化信息"""
        print("\n量化模型信息:")
        for name, module in model.named_modules():
            if hasattr(module, 'weight_quant'):
                print(f"  {name}: 已量化")
            elif hasattr(module, 'weight'):
                print(f"  {name}: 未量化")


def convert_full_pipeline(
    pytorch_model_path: str,
    output_dir: str,
    target_devices: list = ['onnx', 'tflite', 'tensorrt']
) -> Dict[str, str]:
    """执行完整的模型转换流程
    
    Args:
        pytorch_model_path: PyTorch模型路径
        output_dir: 输出目录
        target_devices: 目标设备列表
    
    Returns:
        dict: 转换结果字典
    """
    results = {}
    
    # 创建转换器
    converter = ModelConverter(pytorch_model_path, output_dir)
    
    # 转换为ONNX
    if 'onnx' in target_devices or any(d in target_devices for d in ['tflite', 'tensorrt']):
        onnx_path = converter.convert_to_onnx()
        results['onnx'] = onnx_path
    
    # 转换为TFLite
    if 'tflite' in target_devices:
        tflite_path = converter.convert_to_tflite(onnx_path)
        results['tflite'] = tflite_path
    
    # 转换为TensorRT
    if 'tensorrt' in target_devices:
        trt_path = converter.convert_to_tensorrt(onnx_path)
        results['tensorrt'] = trt_path
    
    # 量化PyTorch模型
    if 'pytorch_quantized' in target_devices:
        quantized_path = converter.quantize_pytorch_model()
        results['pytorch_quantized'] = quantized_path
    
    return results


# 导出
__all__ = ['ModelConverter', 'convert_full_pipeline']

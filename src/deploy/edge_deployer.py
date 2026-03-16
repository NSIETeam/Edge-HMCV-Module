"""
边缘设备部署器
支持Docker镜像构建和STM32/树莓派/Jetson多端部署
"""

import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Optional, List
import yaml


class EdgeDeployer:
    """边缘设备部署器
    
    支持三类边缘设备：
    - STM32H743（MCU）：TFLite Micro框架、C++移植
    - 树莓派4B（中端）：TensorRT框架
    - Jetson Nano（高端）：ONNX Runtime框架
    
    功能：
    - 生成Docker镜像
    - 输出边缘设备运行命令
    - 模型转换步骤（PyTorch→ONNX→TFLite/TensorRT）
    - 部署报告（能耗/延迟/FPS）
    """
    
    def __init__(self, device_type: str, output_dir: str = './deploy'):
        """
        Args:
            device_type: 设备类型
            output_dir: 输出目录
        """
        self.device_type = device_type
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 设备配置
        self.device_configs = {
            'stm32h743': {
                'architecture': 'ARM Cortex-M7',
                'framework': 'TFLite Micro',
                'docker_base': 'none',  # MCU不需要Docker
                'memory_limit': '1MB',
                'quantization': 'int8',
                'model_format': 'tflite'
            },
            'raspberrypi4b': {
                'architecture': 'ARM v8',
                'framework': 'TensorRT',
                'docker_base': 'arm32v7/python:3.8-slim',
                'memory_limit': '4GB',
                'quantization': 'fp16',
                'model_format': 'tensorrt'
            },
            'jetson_nano': {
                'architecture': 'ARM v8.2',
                'framework': 'ONNX Runtime',
                'docker_base': 'nvcr.io/nvidia/l4t-pytorch:r32.7.1-pth1.9-py3',
                'memory_limit': '4GB',
                'quantization': 'fp16',
                'model_format': 'onnx'
            }
        }
        
        # 检查设备类型
        if self.device_type not in self.device_configs:
            raise ValueError(f"不支持的设备类型: {self.device_type}")
        
        self.config = self.device_configs[self.device_type]
        
        # Docker镜像名
        self.docker_image_name = f"edge-hmcv:{self.device_type}"
        
        # 部署报告
        self.deployment_report = {}
    
    def deploy(self, build_docker: bool = False) -> Dict:
        """执行部署流程
        
        Args:
            build_docker: 是否构建Docker镜像
        
        Returns:
            dict: 部署报告
        """
        print("=" * 80)
        print(f"Edge-HMCV {self.device_type.upper()} 部署启动")
        print("=" * 80)
        
        # 1. 准备部署文件
        self._prepare_deployment_files()
        
        # 2. 模型转换
        model_info = self._convert_model()
        
        # 3. 生成Dockerfile（如果需要）
        docker_info = None
        if self.config['docker_base'] != 'none':
            docker_info = self._generate_dockerfile()
            
            if build_docker:
                self._build_docker_image()
        
        # 4. 生成C代码（如果需要）
        c_code_info = None
        if self.device_type == 'stm32h743':
            c_code_info = self._generate_c_code()
        
        # 5. 生成运行脚本
        self._generate_run_scripts()
        
        # 6. 生成部署报告
        self._generate_deployment_report(model_info, docker_info, c_code_info)
        
        # 7. 输出部署摘要
        self._print_deployment_summary()
        
        return self.deployment_report
    
    def _prepare_deployment_files(self):
        """准备部署文件"""
        print("\n准备部署文件...")
        
        # 创建部署目录结构
        deploy_dir = self.output_dir / self.device_type
        deploy_dir.mkdir(parents=True, exist_ok=True)
        
        # 复制核心文件
        files_to_copy = [
            ('main.py', 'main.py'),
            ('requirements.txt', 'requirements.txt'),
        ]
        
        for src, dst in files_to_copy:
            src_path = Path(src)
            if src_path.exists():
                shutil.copy(src_path, deploy_dir / dst)
        
        # 复制源代码目录
        if Path('src').exists():
            deploy_src = deploy_dir / 'src'
            if deploy_src.exists():
                shutil.rmtree(deploy_src)
            shutil.copytree('src', deploy_src)
        
        # 创建模型目录
        models_dir = deploy_dir / 'models'
        models_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建数据目录
        data_dir = deploy_dir / 'data'
        data_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建结果目录
        results_dir = deploy_dir / 'results'
        results_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"部署文件已准备: {deploy_dir}")
    
    def _convert_model(self) -> Dict:
        """模型转换"""
        print(f"\n转换模型为 {self.config['model_format']} 格式...")
        
        model_info = {}
        model_dir = self.output_dir / self.device_type / 'models'
        
        # 查找PyTorch模型
        pytorch_models = list(Path('./models').glob('*.pth'))
        if not pytorch_models:
            print("警告: 未找到PyTorch模型")
            return model_info
        
        pytorch_model = pytorch_models[0]
        print(f"使用PyTorch模型: {pytorch_model}")
        
        # 使用模型转换工具
        try:
            from ..utils.model_converter import ModelConverter
            
            converter = ModelConverter(str(pytorch_model), str(model_dir))
            
            if self.config['model_format'] == 'onnx':
                # 转换为ONNX
                onnx_path = converter.convert_to_onnx()
                model_info['model_path'] = onnx_path
                model_info['model_format'] = 'onnx'
            
            elif self.config['model_format'] == 'tflite':
                # 先转换为ONNX，再转换为TFLite
                onnx_path = converter.convert_to_onnx()
                tflite_path = converter.convert_to_tflite(
                    onnx_path,
                    quantization=self.config['quantization']
                )
                model_info['model_path'] = tflite_path
                model_info['model_format'] = 'tflite'
                model_info['onnx_path'] = onnx_path
            
            elif self.config['model_format'] == 'tensorrt':
                # 先转换为ONNX，再转换为TensorRT
                onnx_path = converter.convert_to_onnx()
                trt_path = converter.convert_to_tensorrt(
                    onnx_path,
                    precision=self.config['quantization']
                )
                model_info['model_path'] = trt_path
                model_info['model_format'] = 'tensorrt'
                model_info['onnx_path'] = onnx_path
            
            print(f"模型转换成功: {model_info['model_path']}")
            
        except Exception as e:
            print(f"错误: 模型转换失败: {e}")
            model_info['error'] = str(e)
        
        return model_info
    
    def _generate_dockerfile(self) -> Dict:
        """生成Dockerfile"""
        print("\n生成Dockerfile...")
        
        deploy_dir = self.output_dir / self.device_type
        dockerfile_path = deploy_dir / 'Dockerfile'
        
        if self.device_type == 'raspberrypi4b':
            dockerfile_content = self._generate_raspberrypi_dockerfile()
        elif self.device_type == 'jetson_nano':
            dockerfile_content = self._generate_jetson_dockerfile()
        else:
            dockerfile_content = "# MCU设备不需要Docker\n"
        
        with open(dockerfile_path, 'w') as f:
            f.write(dockerfile_content)
        
        print(f"Dockerfile已生成: {dockerfile_path}")
        
        return {
            'dockerfile_path': str(dockerfile_path),
            'base_image': self.config['docker_base']
        }
    
    def _generate_raspberrypi_dockerfile(self) -> str:
        """生成树莓派Dockerfile"""
        return f"""# Edge-HMCV 树莓派4B部署
FROM {self.config['docker_base']}

# 设置工作目录
WORKDIR /app

# 安装系统依赖
RUN apt-get update && apt-get install -y \\
    python3-dev \\
    libglib2.0-0 \\
    libsm6 \\
    libxext6 \\
    libxrender-dev \\
    libgomp1 \\
    && rm -rf /var/lib/apt/lists/*

# 复制依赖文件
COPY requirements.txt .

# 安装Python依赖
RUN pip install --no-cache-dir -r requirements.txt

# 安装TensorRT（如果可用）
RUN pip install --no-cache-dir \\
    tensorrt \\
    nvidia-tensorrt \\
    || echo "TensorRT不可用，跳过"

# 复制源代码和模型
COPY src/ ./src/
COPY models/ ./models/
COPY main.py .

# 设置环境变量
ENV PYTHONUNBUFFERED=1
ENV DEVICE_TYPE=raspberrypi4b

# 暴露端口（如果需要）
# EXPOSE 8080

# 设置入口命令
CMD ["python", "main.py", "infer", \\
     "--model_path", "/app/models/edge_hmcv_tensorrt.trt", \\
     "--input", "/app/data", \\
     "--output", "/app/results"]
"""
    
    def _generate_jetson_dockerfile(self) -> str:
        """生成Jetson Nano Dockerfile"""
        return f"""# Edge-HMCV Jetson Nano部署
FROM {self.config['docker_base']}

# 设置工作目录
WORKDIR /app

# 安装Python依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制源代码和模型
COPY src/ ./src/
COPY models/ ./models/
COPY main.py .

# 设置环境变量
ENV PYTHONUNBUFFERED=1
ENV CUDA_VISIBLE_DEVICES=0
ENV DEVICE_TYPE=jetson_nano

# 设置入口命令
CMD ["python", "main.py", "infer", \\
     "--model_path", "/app/models/edge_hmcv.onnx", \\
     "--input", "/app/data", \\
     "--output", "/app/results"]
"""
    
    def _build_docker_image(self):
        """构建Docker镜像"""
        print(f"\n构建Docker镜像: {self.docker_image_name}")
        
        deploy_dir = self.output_dir / self.device_type
        
        try:
            # 构建镜像
            subprocess.run(
                f"docker build -t {self.docker_image_name} {deploy_dir}",
                shell=True,
                check=True
            )
            
            print(f"Docker镜像构建成功: {self.docker_image_name}")
            
            # 获取镜像信息
            result = subprocess.run(
                f"docker images {self.docker_image_name}",
                shell=True,
                capture_output=True,
                text=True
            )
            print(result.stdout)
            
        except subprocess.CalledProcessError as e:
            print(f"错误: Docker镜像构建失败: {e}")
    
    def _generate_c_code(self) -> Dict:
        """生成C代码（用于STM32）"""
        print("\n生成STM32 C代码...")
        
        deploy_dir = self.output_dir / self.device_type
        
        # 生成C头文件
        try:
            from ..utils.model_converter import ModelConverter
            
            # 查找TFLite模型
            tflite_models = list((deploy_dir / 'models').glob('*.tflite'))
            if not tflite_models:
                print("警告: 未找到TFLite模型")
                return {}
            
            converter = ModelConverter("", str(deploy_dir / 'models'))
            header_path = converter.export_to_c_header(
                str(tflite_models[0]),
                output_name='edge_hmcv_model.h',
                array_name='g_model_data'
            )
            
            # 生成C源文件模板
            c_source = """/**
 * Edge-HMCV STM32 部署
 * 使用TFLite Micro进行推理
 */

#include "edge_hmcv_model.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"

// 全局变量
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input_tensor = nullptr;
TfLiteTensor* output_tensor = nullptr;

// Tensor arena (调整大小以适应设备内存)
constexpr int kTensorArenaSize = 300 * 1024;  // 300KB
uint8_t tensor_arena[kTensorArenaSize];

// 初始化模型
int edge_hmcv_init(void) {
    // 加载模型
    model = tflite::GetModel(g_model_data);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        return -1;  // 版本不匹配
    }
    
    // 创建操作解析器
    static tflite::MicroMutableOpResolver<10> resolver;
    resolver.AddConv2D();
    resolver.AddDepthwiseConv2D();
    resolver.AddFullyConnected();
    resolver.AddReshape();
    resolver.AddMaxPool2D();
    resolver.AddAveragePool2D();
    resolver.AddRelu();
    resolver.AddQuantize();
    resolver.AddDequantize();
    resolver.AddSoftmax();
    
    // 创建解释器
    static tflite::MicroInterpreter static_interpreter(
        model, resolver, tensor_arena, kTensorArenaSize);
    interpreter = &static_interpreter;
    
    // 分配张量
    TfLiteStatus allocate_status = interpreter->AllocateTensors();
    if (allocate_status != kTfLiteOk) {
        return -2;  // 张量分配失败
    }
    
    // 获取输入/输出张量指针
    input_tensor = interpreter->input(0);
    output_tensor = interpreter->output(0);
    
    return 0;  // 成功
}

// 推理
int edge_hmcv_inference(const uint8_t* input_data, float* output_data) {
    if (!interpreter || !input_tensor || !output_tensor) {
        return -1;  // 未初始化
    }
    
    // 准备输入
    memcpy(input_tensor->data.uint8, input_data,
           input_tensor->bytes);
    
    // 运行推理
    TfLiteStatus invoke_status = interpreter->Invoke();
    if (invoke_status != kTfLiteOk) {
        return -2;  // 推理失败
    }
    
    // 获取输出
    memcpy(output_data, output_tensor->data.f,
           output_tensor->bytes);
    
    return 0;  // 成功
}

// 获取模型信息
void edge_hmcv_get_model_info(int* input_size, int* output_size) {
    if (input_size) {
        *input_size = input_tensor->dims->data[0] * 
                      input_tensor->dims->data[1] *
                      input_tensor->dims->data[2] *
                      input_tensor->dims->data[3];
    }
    
    if (output_size) {
        *output_size = output_tensor->dims->data[1];
    }
}
"""
            
            c_source_path = deploy_dir / 'edge_hmcv_stm32.c'
            with open(c_source_path, 'w') as f:
                f.write(c_source)
            
            print(f"C代码已生成:")
            print(f"  头文件: {header_path}")
            print(f"  源文件: {c_source_path}")
            
            return {
                'header_path': header_path,
                'source_path': str(c_source_path)
            }
            
        except Exception as e:
            print(f"错误: C代码生成失败: {e}")
            return {}
    
    def _generate_run_scripts(self):
        """生成运行脚本"""
        print("\n生成运行脚本...")
        
        deploy_dir = self.output_dir / self.device_type
        
        if self.device_type in ['raspberrypi4b', 'jetson_nano']:
            # Docker运行脚本
            run_script = f"""#!/bin/bash
# Edge-HMCV {self.device_type} 运行脚本

# Docker运行
docker run -it --rm \\
    -v $(pwd)/data:/app/data \\
    -v $(pwd)/models:/app/models \\
    -v $(pwd)/results:/app/results \\
    --device=/dev/video0 \\
    --privileged \\
    {self.docker_image_name} \\
    python main.py infer \\
        --model_path /app/models/edge_hmcv_tensorrt.trt \\
        --input /app/data \\
        --output /app/results
"""
            run_script_path = deploy_dir / 'run_docker.sh'
            with open(run_script_path, 'w') as f:
                f.write(run_script)
            
            # 设置可执行权限
            os.chmod(run_script_path, 0o755)
            print(f"  Docker运行脚本: {run_script_path}")
        
        elif self.device_type == 'stm32h743':
            # STM32部署说明
            deploy_readme = f"""# Edge-HMCV STM32 部署指南

## 1. 环境准备

### STM32CubeIDE
- 下载并安装STM32CubeIDE
- 导入生成的C代码到项目中

### TFLite Micro
- 克隆TensorFlow仓库
- 将`tflite-micro`文件夹复制到项目中

## 2. 项目配置

### 内存配置
- 调整`kTensorArenaSize`以适应可用RAM
- STM32H743通常有1MB SRAM

### 外设配置
- 配置相机接口（DCMI）
- 配置音频接口（SAI/I2S）
- 配置存储接口（SD卡）

## 3. 编译和烧录

1. 在STM32CubeIDE中打开项目
2. 配置编译选项
3. 编译项目
4. 连接ST-Link
5. 烧录到开发板

## 4. 运行

```c
// 初始化
if (edge_hmcv_init() != 0) {
    // 初始化失败处理
}

// 准备输入数据
uint8_t input_data[224*224*3];
// ... 填充输入数据 ...

// 推理
float output_data[50];
if (edge_hmcv_inference(input_data, output_data) == 0) {
    // 处理输出
    for (int i = 0; i < 50; i++) {
        printf("Class %d: %.2f\\n", i, output_data[i]);
    }
}
```

## 5. 性能优化

- 使用DMA加速数据传输
- 使用DSP指令加速计算
- 启用编译器优化（-O2/-O3）
- 使用内部SRAM减少访问延迟

## 6. 测试

- 测试推理速度（目标<200ms/帧）
- 测试内存使用（目标<1MB）
- 测试功耗（目标<0.5W）
"""
            deploy_readme_path = deploy_dir / 'DEPLOYMENT.md'
            with open(deploy_readme_path, 'w') as f:
                f.write(deploy_readme)
            
            print(f"  部署指南: {deploy_readme_path}")
    
    def _generate_deployment_report(self, model_info, docker_info, c_code_info):
        """生成部署报告"""
        report = {
            'device_type': self.device_type,
            'architecture': self.config['architecture'],
            'framework': self.config['framework'],
            'model_info': model_info,
            'docker_info': docker_info,
            'c_code_info': c_code_info,
            'performance_estimates': self._estimate_performance()
        }
        
        # 保存为JSON
        report_path = self.output_dir / self.device_type / 'deployment_report.json'
        with open(report_path, 'w') as f:
            import json
            json.dump(report, f, indent=2)
        
        print(f"部署报告已保存: {report_path}")
        
        self.deployment_report = report
    
    def _estimate_performance(self) -> Dict:
        """估算性能指标"""
        estimates = {
            'inference_latency': 'Unknown',
            'fps': 'Unknown',
            'power_consumption': 'Unknown',
            'memory_usage': 'Unknown'
        }
        
        if self.device_type == 'stm32h743':
            estimates = {
                'inference_latency': '<200ms/帧',
                'fps': '~5 FPS',
                'power_consumption': '<0.5W',
                'memory_usage': '<1MB'
            }
        elif self.device_type == 'raspberrypi4b':
            estimates = {
                'inference_latency': '<50ms/帧',
                'fps': '~20 FPS',
                'power_consumption': '~5W',
                'memory_usage': '~100MB'
            }
        elif self.device_type == 'jetson_nano':
            estimates = {
                'inference_latency': '<10ms/帧',
                'fps': '~100 FPS',
                'power_consumption': '~10W',
                'memory_usage': '~200MB'
            }
        
        return estimates
    
    def _print_deployment_summary(self):
        """打印部署摘要"""
        print("\n" + "=" * 80)
        print("部署完成！")
        print("=" * 80)
        print(f"\n设备类型: {self.device_type}")
        print(f"架构: {self.config['architecture']}")
        print(f"框架: {self.config['framework']}")
        
        if self.deployment_report.get('docker_info'):
            print(f"\nDocker镜像: {self.docker_image_name}")
        
        if self.deployment_report.get('c_code_info'):
            print(f"\nC代码:")
            print(f"  头文件: {self.deployment_report['c_code_info'].get('header_path')}")
            print(f"  源文件: {self.deployment_report['c_code_info'].get('source_path')}")
        
        if self.deployment_report.get('performance_estimates'):
            perf = self.deployment_report['performance_estimates']
            print(f"\n性能估算:")
            print(f"  推理延迟: {perf['inference_latency']}")
            print(f"  FPS: {perf['fps']}")
            print(f"  功耗: {perf['power_consumption']}")
            print(f"  内存: {perf['memory_usage']}")
        
        print(f"\n部署目录: {self.output_dir / self.device_type}")
        print("=" * 80)

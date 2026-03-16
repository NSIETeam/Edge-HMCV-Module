# Edge-HMCV 树莓派4B部署
FROM arm32v7/python:3.8-slim

# 设置工作目录
WORKDIR /app

# 设置环境变量
ENV PYTHONUNBUFFERED=1
ENV DEBIAN_FRONTEND=noninteractive

# 安装系统依赖
RUN apt-get update && apt-get install -y \
    python3-dev \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libopenblas-dev \
    liblapack-dev \
    wget \
    && rm -rf /var/lib/apt/lists/*

# 升级pip
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# 复制依赖文件
COPY requirements.txt .

# 安装Python依赖（轻量化版本）
RUN pip install --no-cache-dir --no-deps \
    torch==1.9.0+cpu \
    torchvision==0.10.0+cpu \
    -f https://download.pytorch.org/whl/torch_stable.html || \
    pip install --no-cache-dir torch torchvision opencv-python-headless numpy pillow

# 安装其他依赖
RUN pip install --no-cache-dir \
    PyYAML \
    scikit-learn \
    onnx \
    onnxruntime \
    matplotlib \
    seaborn \
    tqdm

# 复制源代码和模型
COPY src/ ./src/
COPY models/ ./models/
COPY main.py .

# 创建必要的目录
RUN mkdir -p /app/data /app/results /app/logs

# 设置权限
RUN chmod +x main.py

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import sys; sys.exit(0)" || exit 1

# 暴露端口（如果需要REST API）
# EXPOSE 8080

# 设置入口命令
CMD ["python", "main.py", "infer", \
     "--model_path", "/app/models/edge_hmcv_sola.pth", \
     "--input", "/app/data", \
     "--output", "/app/results"]

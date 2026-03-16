"""
日志管理工具
支持文件日志、TensorBoard日志和终端输出
"""

import os
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any
import json


class Logger:
    """日志管理器
    
    功能：
    - 文件日志记录
    - 终端输出
    - TensorBoard集成
    - 结构化日志（JSON格式）
    - 多级别日志（DEBUG/INFO/WARNING/ERROR）
    """
    
    def __init__(
        self,
        name: str = 'EdgeHMCV',
        log_dir: str = './logs',
        log_level: str = 'INFO',
        use_tensorboard: bool = False
    ):
        """
        Args:
            name: 日志器名称
            log_dir: 日志目录
            log_level: 日志级别
            use_tensorboard: 是否使用TensorBoard
        """
        self.name = name
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.use_tensorboard = use_tensorboard
        
        # 创建日志器
        self.logger = logging.getLogger(name)
        self.logger.setLevel(getattr(logging, log_level.upper()))
        
        # 清除已有的处理器
        self.logger.handlers.clear()
        
        # 添加处理器
        self._add_handlers()
        
        # TensorBoard写入器
        self.tb_writer = None
        if use_tensorboard:
            self._init_tensorboard()
        
        # 统计信息
        self.epoch_metrics = {}
    
    def _add_handlers(self):
        """添加日志处理器"""
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        # 终端处理器
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)
        
        # 文件处理器
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = self.log_dir / f'{self.name}_{timestamp}.log'
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)
        
        # 错误日志文件
        error_file = self.log_dir / f'{self.name}_error_{timestamp}.log'
        error_handler = logging.FileHandler(error_file, encoding='utf-8')
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(formatter)
        self.logger.addHandler(error_handler)
    
    def _init_tensorboard(self):
        """初始化TensorBoard"""
        try:
            from torch.utils.tensorboard import SummaryWriter
            
            tb_dir = self.log_dir / 'tensorboard'
            tb_dir.mkdir(parents=True, exist_ok=True)
            self.tb_writer = SummaryWriter(tb_dir)
            self.logger.info(f"TensorBoard已初始化: {tb_dir}")
        except ImportError:
            self.logger.warning("TensorBoard不可用，请安装tensorboard")
            self.use_tensorboard = False
    
    def debug(self, message: str, **kwargs):
        """记录DEBUG级别日志"""
        self.logger.debug(message, **kwargs)
    
    def info(self, message: str, **kwargs):
        """记录INFO级别日志"""
        self.logger.info(message, **kwargs)
    
    def warning(self, message: str, **kwargs):
        """记录WARNING级别日志"""
        self.logger.warning(message, **kwargs)
    
    def error(self, message: str, **kwargs):
        """记录ERROR级别日志"""
        self.logger.error(message, **kwargs)
    
    def critical(self, message: str, **kwargs):
        """记录CRITICAL级别日志"""
        self.logger.critical(message, **kwargs)
    
    def log_metrics(self, metrics: Dict[str, float], step: int, prefix: str = ""):
        """记录指标到TensorBoard
        
        Args:
            metrics: 指标字典
            step: 步数
            prefix: 指标前缀
        """
        if self.tb_writer is None:
            return
        
        for key, value in metrics.items():
            name = f"{prefix}/{key}" if prefix else key
            self.tb_writer.add_scalar(name, value, step)
        
        # 保存到epoch统计
        if prefix:
            for key, value in metrics.items():
                metric_key = f"{prefix}_{key}"
                if metric_key not in self.epoch_metrics:
                    self.epoch_metrics[metric_key] = []
                self.epoch_metrics[metric_key].append(value)
    
    def log_histogram(self, values, step: int, name: str):
        """记录直方图到TensorBoard"""
        if self.tb_writer is not None:
            self.tb_writer.add_histogram(name, values, step)
    
    def log_images(self, images, step: int, name: str):
        """记录图像到TensorBoard"""
        if self.tb_writer is not None:
            import torch
            if isinstance(images, torch.Tensor):
                self.tb_writer.add_images(name, images, step)
    
    def log_hyperparams(self, hparams: Dict[str, Any], metrics: Dict[str, float]):
        """记录超参数到TensorBoard"""
        if self.tb_writer is not None:
            self.tb_writer.add_hparams(hparams, metrics)
    
    def save_epoch_metrics(self, epoch: int):
        """保存epoch指标到文件"""
        if not self.epoch_metrics:
            return
        
        metrics_file = self.log_dir / 'epoch_metrics.json'
        
        # 加载已有指标
        if metrics_file.exists():
            with open(metrics_file, 'r', encoding='utf-8') as f:
                all_metrics = json.load(f)
        else:
            all_metrics = {}
        
        # 添加当前epoch指标
        all_metrics[f'epoch_{epoch}'] = self.epoch_metrics
        
        # 保存
        with open(metrics_file, 'w', encoding='utf-8') as f:
            json.dump(all_metrics, f, indent=2)
        
        # 清空当前epoch指标
        self.epoch_metrics = {}
    
    def close(self):
        """关闭日志器"""
        for handler in self.logger.handlers[:]:
            handler.close()
            self.logger.removeHandler(handler)
        
        if self.tb_writer is not None:
            self.tb_writer.close()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def setup_logger(
    name: str = 'EdgeHMCV',
    log_dir: str = './logs',
    log_level: str = 'INFO',
    use_tensorboard: bool = False
) -> Logger:
    """设置日志器（便捷函数）
    
    Args:
        name: 日志器名称
        log_dir: 日志目录
        log_level: 日志级别
        use_tensorboard: 是否使用TensorBoard
    
    Returns:
        Logger: 日志器实例
    """
    logger = Logger(name, log_dir, log_level, use_tensorboard)
    return logger


# 导出
__all__ = ['Logger', 'setup_logger']

"""
模型模块包
包含轻量特征提取器、聚类模型和多模态融合模型
"""

from .mobilenet_extractor import MobileNetV2Extractor
from .edge_hmcv_model import EdgeHMCVModel

__all__ = ['MobileNetV2Extractor', 'EdgeHMCVModel']

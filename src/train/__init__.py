"""
训练模块包
包含Sola少样本训练器和常规训练器
"""

from .sola_trainer import SolaTrainer
from .trainer import Trainer

__all__ = ['SolaTrainer', 'Trainer']

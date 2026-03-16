"""
Sola少样本训练器
基于元学习的少样本训练策略，支持N-way K-shot训练
"""

import os
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
import numpy as np
from typing import Dict, List, Optional
from tqdm import tqdm
import time
from pathlib import Path

from ..models.edge_hmcv_model import EdgeHMCVModel
from ..data.multimodal_dataset import MultimodalDataset, collate_fn
from ..utils.metrics import MetricsCalculator


class SolaTrainer:
    """Sola少样本训练器（基于元学习）
    
    核心特点：
    - 骨干网络冻结，仅训练分类/聚类头
    - 支持小样本数据集训练（50+物种）
    - 轻量化正则化（低Dropout=0.05）
    - 自适应学习率调整
    - 支持断点续训和日志保存
    """
    
    def __init__(self, config: Dict):
        """
        Args:
            config: 配置字典
        """
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.checkpoint_dir = Path(config.get('output_dir', './models'))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # 训练配置
        train_config = config.get('training', {})
        sola_config = config.get('sola', {})
        
        self.epochs = train_config.get('epochs', 50)
        self.batch_size = train_config.get('batch_size', 16)
        self.learning_rate = sola_config.get('learning_rate', 0.0001)
        self.weight_decay = sola_config.get('weight_decay', 0.0005)
        self.dropout = sola_config.get('dropout', 0.05)
        self.freeze_backbone = sola_config.get('freeze_backbone', True)
        
        # N-way K-shot设置
        self.shots = sola_config.get('shots', [1, 5, 10])
        self.ways = sola_config.get('ways', 5)
        
        # 混合精度训练
        self.use_amp = train_config.get('mixed_precision', True)
        self.amp_level = train_config.get('amp_level', 'O1')
        self.scaler = GradScaler() if self.use_amp else None
        
        # 检查点配置
        checkpointing = config.get('checkpointing', {})
        self.save_best_only = checkpointing.get('save_best_only', True)
        self.monitor = checkpointing.get('monitor', 'f1_macro')
        self.save_last = checkpointing.get('save_last', True)
        self.save_frequency = checkpointing.get('save_frequency', 5)
        
        # 量化配置
        quant_config = config.get('quantization', {})
        self.enable_quantization = quant_config.get('enable', True)
        self.channel_pruning_ratio = quant_config.get('channel_pruning_ratio', 0.5)
        
        # 创建模型
        self.model = self._create_model()
        self.model.to(self.device)
        
        # 冻结骨干网络（如果需要）
        if self.freeze_backbone:
            self.model.freeze_backbone()
        
        # 创建优化器
        self.optimizer = self._create_optimizer()
        
        # 创建学习率调度器
        self.scheduler = self._create_scheduler()
        
        # 损失函数
        self.criterion = nn.CrossEntropyLoss()
        
        # 指标计算器
        self.metrics_calculator = MetricsCalculator()
        
        # 训练状态
        self.current_epoch = 0
        self.best_metric = 0.0
        self.global_step = 0
        
        # 日志
        self.train_history = []
        self.val_history = []
    
    def _create_model(self) -> EdgeHMCVModel:
        """创建模型"""
        model = EdgeHMCVModel(self.config)
        return model
    
    def _create_optimizer(self) -> optim.Optimizer:
        """创建优化器"""
        optimizer_config = self.config.get('training', {}).get('optimizer', {})
        optimizer_type = optimizer_config.get('type', 'AdamW')
        
        # 只训练可训练的参数
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        
        if optimizer_type == 'AdamW':
            betas = optimizer_config.get('betas', [0.9, 0.999])
            optimizer = optim.AdamW(
                trainable_params,
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
                betas=betas
            )
        elif optimizer_type == 'Adam':
            optimizer = optim.Adam(
                trainable_params,
                lr=self.learning_rate,
                weight_decay=self.weight_decay
            )
        elif optimizer_type == 'SGD':
            optimizer = optim.SGD(
                trainable_params,
                lr=self.learning_rate,
                momentum=0.9,
                weight_decay=self.weight_decay
            )
        else:
            raise ValueError(f"不支持的优化器类型: {optimizer_type}")
        
        return optimizer
    
    def _create_scheduler(self) -> optim.lr_scheduler._LRScheduler:
        """创建学习率调度器"""
        scheduler_config = self.config.get('training', {}).get('scheduler', {})
        scheduler_type = scheduler_config.get('type', 'CosineAnnealingLR')
        
        if scheduler_type == 'CosineAnnealingLR':
            T_max = scheduler_config.get('T_max', self.epochs)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=T_max
            )
        elif scheduler_type == 'ReduceLROnPlateau':
            mode = 'max' if self.monitor.startswith('acc') or 'f1' in self.monitor else 'min'
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode=mode,
                factor=0.5,
                patience=5
            )
        elif scheduler_type == 'StepLR':
            step_size = scheduler_config.get('step_size', 10)
            gamma = scheduler_config.get('gamma', 0.1)
            scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=step_size,
                gamma=gamma
            )
        else:
            raise ValueError(f"不支持的调度器类型: {scheduler_type}")
        
        return scheduler
    
    def train(self):
        """训练主函数"""
        print("=" * 80)
        print("Edge-HMCV Sola少样本训练启动")
        print("=" * 80)
        
        # 加载数据集
        print("\n加载数据集...")
        train_dataset, val_dataset = self._load_datasets()
        
        # 创建数据加载器
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=4,
            collate_fn=collate_fn
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=4,
            collate_fn=collate_fn
        )
        
        print(f"训练集样本数: {len(train_dataset)}")
        print(f"验证集样本数: {len(val_dataset)}")
        print(f"批次大小: {self.batch_size}")
        
        # 打印模型信息
        model_info = self.model.get_model_info()
        print(f"\n模型参数:")
        print(f"  总参数: {model_info['total_params']:,}")
        print(f"  可训练参数: {model_info['trainable_params']:,}")
        print(f"  冻结参数: {model_info['frozen_params']:,}")
        
        # 开始训练
        print("\n开始训练...")
        best_val_metric = 0.0
        
        for epoch in range(self.current_epoch, self.epochs):
            self.current_epoch = epoch
            
            # 训练一个epoch
            train_metrics = self._train_epoch(train_loader, epoch)
            self.train_history.append(train_metrics)
            
            # 验证
            val_metrics = self._validate(val_loader, epoch)
            self.val_history.append(val_metrics)
            
            # 打印训练信息
            self._print_epoch_info(epoch, train_metrics, val_metrics)
            
            # 学习率调度
            if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val_metrics[self.monitor])
            else:
                self.scheduler.step()
            
            # 保存检查点
            current_metric = val_metrics[self.monitor]
            is_best = current_metric > best_val_metric
            
            if is_best:
                best_val_metric = current_metric
            
            if (self.save_best_only and is_best) or \
               (not self.save_best_only and (epoch + 1) % self.save_frequency == 0):
                self._save_checkpoint(epoch, val_metrics, is_best)
            
            if self.save_last:
                self._save_checkpoint(epoch, val_metrics, is_best, filename='last_checkpoint.pth')
        
        # 训练完成
        print("\n" + "=" * 80)
        print(f"训练完成！最佳{self.monitor}: {best_val_metric:.4f}")
        print("=" * 80)
        
        # 量化模型
        if self.enable_quantization:
            self._quantize_model()
    
    def _train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int
    ) -> Dict:
        """训练一个epoch"""
        self.model.train()
        
        total_loss = 0.0
        all_predictions = []
        all_labels = []
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.epochs}")
        
        for batch_idx, batch in enumerate(pbar):
            # 转移到设备
            rgb = batch.get('rgb')
            if rgb is not None:
                rgb = rgb.to(self.device)
            
            thermal = batch.get('thermal')
            if thermal is not None:
                thermal = thermal.to(self.device)
            
            audio = batch.get('audio')
            if audio is not None:
                audio = audio.to(self.device)
            
            labels = batch['labels'].to(self.device)
            
            # 前向传播
            if self.use_amp:
                with autocast():
                    outputs = self.model(rgb, thermal, audio)
                    predictions = outputs['predictions']
                    loss = self.criterion(predictions, labels)
            else:
                outputs = self.model(rgb, thermal, audio)
                predictions = outputs['predictions']
                loss = self.criterion(predictions, labels)
            
            # 反向传播
            self.optimizer.zero_grad()
            
            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            
            # 统计
            total_loss += loss.item()
            _, predicted = predictions.max(1)
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # 更新进度条
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'lr': f"{self.optimizer.param_groups[0]['lr']:.6f}"
            })
            
            self.global_step += 1
        
        # 计算指标
        train_metrics = self.metrics_calculator.calculate(
            all_predictions, all_labels, loss=total_loss / len(train_loader)
        )
        
        return train_metrics
    
    def _validate(self, val_loader: DataLoader, epoch: int) -> Dict:
        """验证"""
        self.model.eval()
        
        total_loss = 0.0
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f"Valid {epoch+1}/{self.epochs}")
            
            for batch_idx, batch in enumerate(pbar):
                # 转移到设备
                rgb = batch.get('rgb')
                if rgb is not None:
                    rgb = rgb.to(self.device)
                
                thermal = batch.get('thermal')
                if thermal is not None:
                    thermal = thermal.to(self.device)
                
                audio = batch.get('audio')
                if audio is not None:
                    audio = audio.to(self.device)
                
                labels = batch['labels'].to(self.device)
                
                # 前向传播
                outputs = self.model(rgb, thermal, audio)
                predictions = outputs['predictions']
                loss = self.criterion(predictions, labels)
                
                # 统计
                total_loss += loss.item()
                _, predicted = predictions.max(1)
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # 计算指标
        val_metrics = self.metrics_calculator.calculate(
            all_predictions, all_labels, loss=total_loss / len(val_loader)
        )
        
        return val_metrics
    
    def _print_epoch_info(
        self,
        epoch: int,
        train_metrics: Dict,
        val_metrics: Dict
    ):
        """打印epoch信息"""
        print(f"\nEpoch {epoch+1}/{self.epochs}:")
        print(f"  Train - Loss: {train_metrics['loss']:.4f}, "
              f"Acc: {train_metrics['accuracy']:.4f}, "
              f"F1-macro: {train_metrics['f1_macro']:.4f}")
        print(f"  Val   - Loss: {val_metrics['loss']:.4f}, "
              f"Acc: {val_metrics['accuracy']:.4f}, "
              f"F1-macro: {val_metrics['f1_macro']:.4f}")
    
    def _save_checkpoint(
        self,
        epoch: int,
        metrics: Dict,
        is_best: bool,
        filename: Optional[str] = None
    ):
        """保存检查点"""
        if filename is None:
            filename = f'checkpoint_epoch{epoch+1}.pth'
        
        checkpoint_path = self.checkpoint_dir / filename
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics,
            'config': self.config,
            'train_history': self.train_history,
            'val_history': self.val_history,
            'global_step': self.global_step
        }
        
        if self.use_amp and self.scaler is not None:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        
        torch.save(checkpoint, checkpoint_path)
        
        if is_best:
            best_path = self.checkpoint_dir / 'best_model.pth'
            torch.save(checkpoint, best_path)
            print(f"保存最佳模型到: {best_path}")
    
    def _quantize_model(self):
        """量化模型"""
        print("\n量化模型...")
        
        # 动态量化
        quantized_model = torch.quantization.quantize_dynamic(
            self.model,
            {nn.Linear, nn.Conv2d},
            dtype=torch.qint8
        )
        
        # 保存量化模型
        quantized_path = self.checkpoint_dir / 'edge_hmcv_quantized.pth'
        torch.save(quantized_model.state_dict(), quantized_path)
        
        # 导出ONNX
        onnx_path = self.checkpoint_dir / 'edge_hmcv.onnx'
        self.model.eval()
        dummy_rgb = torch.randn(1, 3, 224, 224).to(self.device)
        dummy_thermal = torch.randn(1, 1, 224, 224).to(self.device)
        dummy_audio = torch.randn(1, 16000).to(self.device)
        
        torch.onnx.export(
            quantized_model,
            (dummy_rgb, dummy_thermal, dummy_audio),
            onnx_path,
            export_params=True,
            opset_version=12,
            input_names=['rgb', 'thermal', 'audio'],
            output_names=['predictions']
        )
        
        print(f"量化模型已保存: {quantized_path}")
        print(f"ONNX模型已导出: {onnx_path}")
        
        # 打印模型大小
        model_size = self.model.get_model_info()
        print(f"\n模型大小:")
        print(f"  RGB提取器: {model_size['rgb_extractor_size_mb']:.2f} MB")
        print(f"  热成像提取器: {model_size['thermal_extractor_size_mb']:.2f} MB")
        print(f"  总参数: {model_size['total_params']:,}")
    
    def _load_datasets(self):
        """加载数据集"""
        dataset_path = self.config.get('dataset_path', './data/WildBio-MMD')
        modalities = self.config.get('dataset', {}).get('modalities', ['rgb', 'thermal', 'audio'])
        
        # 训练集
        train_dataset = MultimodalDataset(
            dataset_path=dataset_path,
            modalities=modalities,
            is_train=True
        )
        
        # 验证集（简单划分）
        val_size = int(len(train_dataset) * 0.1)
        train_size = len(train_dataset) - val_size
        
        # 这里简化处理，实际应使用单独的验证集
        train_dataset, val_dataset = torch.utils.data.random_split(
            train_dataset,
            [train_size, val_size]
        )
        
        return train_dataset, val_dataset
    
    def resume(self, checkpoint_path: str):
        """恢复训练"""
        print(f"从检查点恢复训练: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.current_epoch = checkpoint['epoch'] + 1
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.train_history = checkpoint.get('train_history', [])
        self.val_history = checkpoint.get('val_history', [])
        self.global_step = checkpoint.get('global_step', 0)
        
        if self.use_amp and self.scaler is not None and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        print(f"从epoch {self.current_epoch}继续训练")

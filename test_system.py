"""
Edge-HMCV系统测试脚本
测试各个模块的基本功能
"""

import sys
import os
import numpy as np
from pathlib import Path

# 添加src到路径
sys.path.insert(0, str(Path(__file__).parent / 'src'))


def test_imports():
    """测试模块导入"""
    print("=" * 80)
    print("测试 1: 模块导入")
    print("=" * 80)
    
    try:
        # 核心模块
        from src.modules import EdgeSAD, EdgeFA, EdgeCAW, EdgeCKMeans, EdgeDEM
        print("✓ 核心模块导入成功")
        
        # 数据模块
        from src.data import MultimodalDataset, ViewEnhancer
        print("✓ 数据模块导入成功")
        
        # 模型模块
        from src.models import EdgeHMCVModel, MobileNetV2Extractor
        print("✓ 模型模块导入成功")
        
        # 工具模块
        from src.utils import MetricsCalculator, Logger, ModelConverter, Visualizer
        print("✓ 工具模块导入成功")
        
        # 训练和推理模块
        from src.train import SolaTrainer
        from src.infer import EdgeInferencer
        print("✓ 训练和推理模块导入成功")
        
        # 部署模块
        from src.deploy import EdgeDeployer
        print("✓ 部署模块导入成功")
        
        print("\n所有模块导入测试通过！\n")
        return True
        
    except Exception as e:
        print(f"\n✗ 模块导入失败: {e}\n")
        return False


def test_view_enhancer():
    """测试视角增强模块"""
    print("=" * 80)
    print("测试 2: 视角增强模块")
    print("=" * 80)
    
    try:
        from src.data import ViewEnhancer
        
        enhancer = ViewEnhancer()
        
        # 测试RGB增强
        print("\n测试RGB增强...")
        rgb_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        rgb_views = enhancer.enhance_rgb(rgb_image)
        print(f"  ✓ RGB增强成功，生成 {len(rgb_views)} 个视角")
        for i, view in enumerate(rgb_views):
            print(f"    - 视角{i+1}: 形状={view[0].shape}, 置信度={view[1]:.4f}")
        
        # 测试热成像增强
        print("\n测试热成像增强...")
        thermal_image = np.random.randint(0, 255, (224, 224), dtype=np.uint8)
        thermal_views = enhancer.enhance_thermal(thermal_image)
        print(f"  ✓ 热成像增强成功，生成 {len(thermal_views)} 个视角")
        for i, view in enumerate(thermal_views):
            print(f"    - 视角{i+1}: 形状={view[0].shape}, 置信度={view[1]:.4f}")
        
        # 测试音频增强
        print("\n测试音频增强...")
        audio_signal = np.random.randn(16000).astype(np.float32)
        audio_views = enhancer.enhance_audio(audio_signal)
        print(f"  ✓ 音频增强成功，生成 {len(audio_views)} 个视角")
        for i, view in enumerate(audio_views):
            print(f"    - 视角{i+1}: 特征形状={view[0].shape}, 置信度={view[1]:.4f}")
        
        print("\n视角增强模块测试通过！\n")
        return True
        
    except Exception as e:
        print(f"\n✗ 视角增强模块测试失败: {e}\n")
        import traceback
        traceback.print_exc()
        return False


def test_edge_sad():
    """测试Edge-SAD场景自适应判断模块"""
    print("=" * 80)
    print("测试 3: Edge-SAD场景自适应判断模块")
    print("=" * 80)
    
    try:
        from src.modules import EdgeSAD
        
        edge_sad = EdgeSAD()
        
        # 测试场景判断
        print("\n测试场景判断...")
        
        # 场景1: 白天
        print("\n  场景1: 白天")
        rgb_brightness = 180.5
        thermal_delta = 12.3
        audio_snr = 25.0
        
        scene_type, scene_params = edge_sad.determine_scene(
            rgb_brightness, thermal_delta, audio_snr
        )
        print(f"    场景类型: {scene_type}")
        print(f"    场景参数: {scene_params}")
        
        # 场景2: 夜间
        print("\n  场景2: 夜间")
        rgb_brightness = 35.2
        thermal_delta = 8.5
        audio_snr = 18.0
        
        scene_type, scene_params = edge_sad.determine_scene(
            rgb_brightness, thermal_delta, audio_snr
        )
        print(f"    场景类型: {scene_type}")
        print(f"    场景参数: {scene_params}")
        
        # 场景3: 高噪声
        print("\n  场景3: 高噪声")
        rgb_brightness = 120.0
        thermal_delta = 5.2
        audio_snr = 8.0
        
        scene_type, scene_params = edge_sad.determine_scene(
            rgb_brightness, thermal_delta, audio_snr
        )
        print(f"    场景类型: {scene_type}")
        print(f"    场景参数: {scene_params}")
        
        print("\nEdge-SAD模块测试通过！\n")
        return True
        
    except Exception as e:
        print(f"\n✗ Edge-SAD模块测试失败: {e}\n")
        import traceback
        traceback.print_exc()
        return False


def test_edge_fa():
    """测试Edge-FA异构特征对齐模块"""
    print("=" * 80)
    print("测试 4: Edge-FA异构特征对齐模块")
    print("=" * 80)
    
    try:
        from src.modules import EdgeFA
        
        edge_fa = EdgeFA(input_dims={'rgb': 128, 'thermal': 128, 'audio': 13})
        
        # 生成模拟特征
        print("\n生成模拟特征...")
        rgb_feature = np.random.randn(128).astype(np.float32)
        thermal_feature = np.random.randn(128).astype(np.float32)
        audio_feature = np.random.randn(13).astype(np.float32)
        
        print(f"  RGB特征维度: {rgb_feature.shape}")
        print(f"  热成像特征维度: {thermal_feature.shape}")
        print(f"  音频特征维度: {audio_feature.shape}")
        
        # 特征对齐
        print("\n执行特征对齐...")
        aligned_features = edge_fa.align_features(
            rgb=rgb_feature,
            thermal=thermal_feature,
            audio=audio_feature
        )
        
        print(f"  ✓ 对齐后特征维度: {aligned_features.shape}")
        print(f"  ✓ L2范数: {np.linalg.norm(aligned_features):.4f}")
        
        print("\nEdge-FA模块测试通过！\n")
        return True
        
    except Exception as e:
        print(f"\n✗ Edge-FA模块测试失败: {e}\n")
        import traceback
        traceback.print_exc()
        return False


def test_edge_caw():
    """测试Edge-CAW二级置信度计算模块"""
    print("=" * 80)
    print("测试 5: Edge-CAW二级置信度计算模块")
    print("=" * 80)
    
    try:
        from src.modules import EdgeCAW
        
        edge_caw = EdgeCAW()
        
        # 生成模拟视角特征和置信度
        print("\n生成模拟视角特征...")
        rgb_views = [np.random.randn(64) for _ in range(3)]
        thermal_views = [np.random.randn(64) for _ in range(3)]
        audio_views = [np.random.randn(64) for _ in range(3)]
        
        view_confs = {
            'rgb': [0.8, 0.7, 0.75],
            'thermal': [0.85, 0.8, 0.82],
            'audio': [0.7, 0.65, 0.68]
        }
        
        alpha_v = {
            'rgb': 0.5,
            'thermal': 0.3,
            'audio': 0.2
        }
        
        # 计算视角置信度
        print("\n计算视角置信度...")
        view_confidences = edge_caw.calculate_view_confidences(
            rgb_views, thermal_views, audio_views, alpha_v
        )
        print(f"  ✓ RGB视角置信度: {view_confidences['rgb']}")
        print(f"  ✓ 热成像视角置信度: {view_confidences['thermal']}")
        print(f"  ✓ 音频视角置信度: {view_confidences['audio']}")
        
        # 计算模态置信度
        print("\n计算模态置信度...")
        modality_confidences = edge_caw.calculate_modality_confidences(
            view_confidences, view_confs
        )
        print(f"  ✓ RGB模态置信度: {modality_confidences['rgb']:.4f}")
        print(f"  ✓ 热成像模态置信度: {modality_confidences['thermal']:.4f}")
        print(f"  ✓ 音频模态置信度: {modality_confidences['audio']:.4f}")
        
        # 融合特征
        print("\n融合多模态特征...")
        rgb_feature = np.mean(rgb_views, axis=0)
        thermal_feature = np.mean(thermal_views, axis=0)
        audio_feature = np.mean(audio_views, axis=0)
        
        fused_feature = edge_caw.fuse_features(
            rgb_feature, thermal_feature, audio_feature,
            modality_confidences
        )
        print(f"  ✓ 融合特征维度: {fused_feature.shape}")
        print(f"  ✓ 融合权重: RGB={modality_confidences['rgb']:.3f}, "
              f"Thermal={modality_confidences['thermal']:.3f}, "
              f"Audio={modality_confidences['audio']:.3f}")
        
        print("\nEdge-CAW模块测试通过！\n")
        return True
        
    except Exception as e:
        print(f"\n✗ Edge-CAW模块测试失败: {e}\n")
        import traceback
        traceback.print_exc()
        return False


def test_edge_ckmeans():
    """测试Edge-CKMeans置信度耦合聚类模块"""
    print("=" * 80)
    print("测试 6: Edge-CKMeans置信度耦合聚类模块")
    print("=" * 80)
    
    try:
        from src.modules import EdgeCKMeans
        
        edge_ckmeans = EdgeCKMeans(n_clusters=5, max_iterations=20)
        
        # 生成模拟数据
        print("\n生成模拟数据...")
        np.random.seed(42)
        features = np.random.randn(100, 64).astype(np.float32)
        confidences = np.random.uniform(0.3, 0.9, 100).astype(np.float32)
        
        print(f"  特征数量: {len(features)}")
        print(f"  特征维度: {features.shape[1]}")
        print(f"  平均置信度: {np.mean(confidences):.4f}")
        
        # 执行聚类
        print("\n执行置信度加权聚类...")
        labels, centers = edge_ckmeans.cluster(features, confidences)
        
        print(f"  ✓ 聚类完成")
        print(f"  ✓ 聚类标签: {np.unique(labels)}")
        print(f"  ✓ 聚类中心维度: {centers.shape}")
        print(f"  ✓ 聚类迭代次数: {edge_ckmeans.iterations}")
        
        # 分析聚类结果
        print("\n分析聚类结果...")
        for i in range(edge_ckmeans.n_clusters):
            cluster_indices = np.where(labels == i)[0]
            cluster_conf = np.mean(confidences[cluster_indices])
            print(f"  聚类{i+1}: 样本数={len(cluster_indices)}, "
                  f"平均置信度={cluster_conf:.4f}")
        
        print("\nEdge-CKMeans模块测试通过！\n")
        return True
        
    except Exception as e:
        print(f"\n✗ Edge-CKMeans模块测试失败: {e}\n")
        import traceback
        traceback.print_exc()
        return False


def test_edge_dem():
    """测试Edge-DEM动态能耗管理模块"""
    print("=" * 80)
    print("测试 7: Edge-DEM动态能耗管理模块")
    print("=" * 80)
    
    try:
        from src.modules import EdgeDEM
        
        edge_dem = EdgeDEM()
        
        # 测试特征显著性评估
        print("\n测试特征显著性评估...")
        
        # 场景1: 高显著性
        print("\n  场景1: 高显著性")
        edge_density = 0.45
        thermal_ratio = 0.55
        audio_ratio = 0.60
        
        is_significant, significance_score = edge_dem.evaluate_significance(
            edge_density, thermal_ratio, audio_ratio
        )
        print(f"    显著性: {is_significant}")
        print(f"    显著性得分: {significance_score:.4f}")
        
        mode = edge_dem.select_mode(significance_score)
        print(f"    推荐模式: {mode}")
        
        # 场景2: 低显著性
        print("\n  场景2: 低显著性")
        edge_density = 0.20
        thermal_ratio = 0.25
        audio_ratio = 0.30
        
        is_significant, significance_score = edge_dem.evaluate_significance(
            edge_density, thermal_ratio, audio_ratio
        )
        print(f"    显著性: {is_significant}")
        print(f"    显著性得分: {significance_score:.4f}")
        
        mode = edge_dem.select_mode(significance_score)
        print(f"    推荐模式: {mode}")
        
        # 测试模式切换
        print("\n测试模式配置...")
        config = edge_dem.get_mode_config('high_performance')
        print(f"  高性能模式配置: {config}")
        
        config = edge_dem.get_mode_config('low_power')
        print(f"  低功耗模式配置: {config}")
        
        print("\nEdge-DEM模块测试通过！\n")
        return True
        
    except Exception as e:
        print(f"\n✗ Edge-DEM模块测试失败: {e}\n")
        import traceback
        traceback.print_exc()
        return False


def test_metrics():
    """测试指标计算模块"""
    print("=" * 80)
    print("测试 8: 指标计算模块")
    print("=" * 80)
    
    try:
        from src.utils import MetricsCalculator
        
        calculator = MetricsCalculator()
        
        # 生成模拟预测和标签
        print("\n生成模拟预测和标签...")
        np.random.seed(42)
        predictions = np.random.randint(0, 10, 100)
        labels = np.random.randint(0, 10, 100)
        
        # 计算指标
        print("\n计算指标...")
        metrics = calculator.calculate(predictions, labels)
        
        print(f"  ✓ Accuracy: {metrics['accuracy']:.4f}")
        print(f"  ✓ NMI: {metrics['nmi']:.4f}")
        print(f"  ✓ ARI: {metrics['ari']:.4f}")
        print(f"  ✓ F1-macro: {metrics['f1_macro']:.4f}")
        print(f"  ✓ F1-micro: {metrics['f1_micro']:.4f}")
        
        # 计算其他指标
        print("\n计算置信度指标...")
        confidences = np.random.uniform(0.3, 0.95, 100)
        conf_metrics = calculator.calculate_confidence_metrics(confidences)
        
        print(f"  ✓ 平均置信度: {conf_metrics['mean_confidence']:.4f}")
        print(f"  ✓ 高置信度比例: {conf_metrics['high_conf_ratio']:.4f}")
        
        print("\n计算延迟指标...")
        latencies = np.random.uniform(10, 50, 100)
        latency_metrics = calculator.calculate_latency_metrics(latencies, target_fps=30)
        
        print(f"  ✓ 平均延迟: {latency_metrics['mean_latency_ms']:.2f}ms")
        print(f"  ✓ P95延迟: {latency_metrics['p95_latency_ms']:.2f}ms")
        print(f"  ✓ 平均FPS: {latency_metrics['mean_fps']:.2f}")
        
        print("\n指标计算模块测试通过！\n")
        return True
        
    except Exception as e:
        print(f"\n✗ 指标计算模块测试失败: {e}\n")
        import traceback
        traceback.print_exc()
        return False


def test_logger():
    """测试日志模块"""
    print("=" * 80)
    print("测试 9: 日志模块")
    print("=" * 80)
    
    try:
        from src.utils import Logger
        
        # 创建日志器
        print("\n创建日志器...")
        logger = Logger(name='TestLogger', log_dir='./test_logs', log_level='INFO')
        
        # 测试日志记录
        print("\n测试日志记录...")
        logger.info("这是一条INFO日志")
        logger.warning("这是一条WARNING日志")
        logger.debug("这是一条DEBUG日志（不应显示）")
        
        # 测试指标记录
        print("\n测试指标记录...")
        metrics = {
            'accuracy': 0.95,
            'loss': 0.05,
            'f1': 0.94
        }
        logger.log_metrics(metrics, step=1, prefix='train')
        
        logger.info("日志模块测试完成")
        
        # 关闭日志器
        logger.close()
        
        # 检查日志文件
        log_files = list(Path('./test_logs').glob('*.log'))
        print(f"\n  ✓ 生成了 {len(log_files)} 个日志文件")
        for log_file in log_files:
            print(f"    - {log_file.name}")
        
        # 清理
        import shutil
        shutil.rmtree('./test_logs')
        
        print("\n日志模块测试通过！\n")
        return True
        
    except Exception as e:
        print(f"\n✗ 日志模块测试失败: {e}\n")
        import traceback
        traceback.print_exc()
        return False


def run_all_tests():
    """运行所有测试"""
    print("\n")
    print("=" * 80)
    print("Edge-HMCV 系统测试")
    print("=" * 80)
    print("\n")
    
    tests = [
        ("模块导入", test_imports),
        ("视角增强模块", test_view_enhancer),
        ("Edge-SAD模块", test_edge_sad),
        ("Edge-FA模块", test_edge_fa),
        ("Edge-CAW模块", test_edge_caw),
        ("Edge-CKMeans模块", test_edge_ckmeans),
        ("Edge-DEM模块", test_edge_dem),
        ("指标计算模块", test_metrics),
        ("日志模块", test_logger)
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n✗ {test_name}测试异常: {e}\n")
            results.append((test_name, False))
    
    # 打印测试总结
    print("\n")
    print("=" * 80)
    print("测试总结")
    print("=" * 80)
    print("\n")
    
    for test_name, result in results:
        status = "✓ 通过" if result else "✗ 失败"
        print(f"{test_name}: {status}")
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    print("\n")
    print(f"总计: {passed}/{total} 个测试通过")
    print(f"通过率: {passed/total*100:.1f}%")
    print("\n")
    
    return passed == total


if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)

"""
模态内多视角增强模块
支持三种模态各3个核心增强视角，基于OpenCV/Numpy实现
"""

import numpy as np
import cv2
from scipy import signal
from typing import Dict, Tuple


class ViewEnhancer:
    """视角增强器
    
    支持三种模态：
    - 可见光RGB：基础清晰/轮廓强化/细节保留三视角
    - 热成像：对比度增强/轮廓提取/细节增强三视角
    - 环境音频：频谱清晰/特征强化/噪声抑制三视角
    """
    
    def __init__(self):
        """初始化视角增强器"""
        pass
    
    def enhance(self, data: Dict) -> Dict:
        """对数据进行多视角增强
        
        Args:
            data: 数据字典，包含rgb/thermal/audio
        
        Returns:
            dict: 各模态的三视角增强数据
        """
        views = {}
        
        # RGB三视角增强
        if data.get('rgb') is not None:
            views['rgb'] = self._enhance_rgb(data['rgb'])
        
        # 热成像三视角增强
        if data.get('thermal') is not None:
            views['thermal'] = self._enhance_thermal(data['thermal'])
        
        # 音频三视角增强
        if data.get('audio') is not None:
            views['audio'] = self._enhance_audio(data['audio'])
        
        return views
    
    def _enhance_rgb(self, rgb_image: np.ndarray) -> Dict:
        """RGB三视角增强
        
        1. 基础清晰视角（CLAHE，轮廓清晰度）
        2. 轮廓强化视角（CLAHE+Canny，边缘完整性）
        3. 细节保留视角（MSRCR，纹理熵值）
        """
        # 转换为灰度图
        if len(rgb_image.shape) == 3:
            gray = cv2.cvtColor((rgb_image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        else:
            gray = (rgb_image * 255).astype(np.uint8)
        
        views = {}
        
        # 视角1：CLAHE增强
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced_clahe = clahe.apply(gray)
        views['view_0'] = (enhanced_clahe / 255.0).astype(np.float32)
        
        # 视角2：CLAHE+Canny边缘检测
        enhanced_edge = clahe.apply(gray)
        edges = cv2.Canny(enhanced_edge, 50, 150)
        views['view_1'] = (edges / 255.0).astype(np.float32)
        
        # 视角3：MSRCR多尺度Retinex
        msrcr = self._msrcr(gray)
        views['view_2'] = (msrcr / 255.0).astype(np.float32)
        
        # 计算各视角置信度指标
        views['confidence'] = {
            'view_0': self._calculate_clarity(enhanced_clahe),
            'view_1': self._calculate_edge_integrity(edges),
            'view_2': self._calculate_texture_entropy(msrcr)
        }
        
        return views
    
    def _enhance_thermal(self, thermal_image: np.ndarray) -> Dict:
        """热成像三视角增强
        
        1. 对比度增强视角（CLAHE，热区对比度）
        2. 轮廓提取视角（Sobel+二值化，热轮廓完整性）
        3. 细节增强视角（Gamma矫正，热纹理丰富度）
        """
        # 转换为灰度图
        if len(thermal_image.shape) == 3:
            gray = cv2.cvtColor((thermal_image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        else:
            gray = (thermal_image * 255).astype(np.uint8)
        
        views = {}
        
        # 视角1：CLAHE对比度增强
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced_clahe = clahe.apply(gray)
        views['view_0'] = (enhanced_clahe / 255.0).astype(np.float32)
        
        # 视角2：Sobel+二值化轮廓提取
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        sobel = np.sqrt(sobel_x**2 + sobel_y**2)
        _, binary = cv2.threshold(sobel.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        views['view_1'] = (binary / 255.0).astype(np.float32)
        
        # 视角3：Gamma矫正细节增强
        gamma = 1.5  # 增强暗部细节
        gamma_corrected = self._gamma_correction(gray, gamma)
        views['view_2'] = (gamma_corrected / 255.0).astype(np.float32)
        
        # 计算各视角置信度指标
        views['confidence'] = {
            'view_0': self._calculate_contrast(enhanced_clahe),
            'view_1': self._calculate_edge_integrity(binary),
            'view_2': self._calculate_texture_entropy(gamma_corrected)
        }
        
        return views
    
    def _enhance_audio(self, audio_data: np.ndarray) -> Dict:
        """环境音频三视角增强
        
        1. 频谱清晰视角（短时傅里叶变换，频谱信噪比）
        2. 特征强化视角（梅尔倒谱变换，特征峰度）
        3. 噪声抑制视角（维纳滤波，噪声抑制率）
        """
        views = {}
        
        # 确保音频长度足够
        if len(audio_data) < 1024:
            audio_data = np.pad(audio_data, (0, 1024 - len(audio_data)), 'constant')
        
        # 视角1：短时傅里叶变换（STFT）
        f, t, Zxx = signal.spectrogram(audio_data, fs=16000, nperseg=256, noverlap=128)
        spectrogram = np.abs(Zxx)
        # 归一化
        spectrogram = spectrogram / (np.max(spectrogram) + 1e-6)
        views['view_0'] = spectrogram.astype(np.float32)
        
        # 视角2：梅尔倒谱变换（MFCC）
        mfcc = self._extract_mfcc(audio_data, sample_rate=16000, n_mfcc=13)
        views['view_1'] = mfcc.astype(np.float32)
        
        # 视角3：维纳滤波噪声抑制
        filtered = self._wiener_filter(audio_data)
        views['view_2'] = filtered.astype(np.float32)
        
        # 计算各视角置信度指标
        views['confidence'] = {
            'view_0': self._calculate_spectral_snr(spectrogram),
            'view_1': self._calculate_kurtosis(mfcc),
            'view_2': self._calculate_noise_reduction(audio_data, filtered)
        }
        
        return views
    
    def _msrcr(self, image: np.ndarray) -> np.ndarray:
        """多尺度Retinex（MSRCR）"""
        # 简化版MSRCR（简化版）
        float_img = image.astype(np.float32) / 255.0
        
        # 多尺度处理
        scales = [1, 0.5, 0.25]
        result = np.zeros_like(float_img)
        
        for scale in scales:
            # 调整大小
            if scale != 1:
                h, w = float_img.shape
                new_h, new_w = int(h * scale), int(w * scale)
                scaled = cv2.resize(float_img, (new_w, new_h))
                scaled = cv2.resize(scaled, (w, h))
            else:
                scaled = float_img
            
            # 恢复Retinex（简化为Gamma校正）
            result += self._gamma_correction((scaled * 255).astype(np.uint8), 0.8) / 255.0
        
        result /= len(scales)
        return (result * 255).astype(np.uint8)
    
    def _gamma_correction(self, image: np.ndarray, gamma: float) -> np.ndarray:
        """Gamma校正"""
        # 构建查找表
        table = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
        return cv2.LUT(image, table)
    
    def _extract_mfcc(self, audio_data: np.ndarray, sample_rate: int, n_mfcc: int = 13) -> np.ndarray:
        """提取MFCC特征"""
        from scipy.fftpack import dct
        
        # 预分帧
        frame_length = 512
        frame_shift = 256
        frames = []
        
        for i in range(0, len(audio_data) - frame_length, frame_shift):
            frame = audio_data[i:i + frame_length]
            
            # 预加权窗
            window = np.hanning(frame_length)
            frame_windowed = frame * window
            
            # FFT
            fft_result = np.fft.fft(frame_windowed)
            power_spectrum = np.abs(fft_result[:frame_length // 2]) ** 2
            
            # 梅尔滤波器组（简化版）
            mel_filters = np.zeros((n_mfcc, len(power_spectrum)))
            for m in range(n_mfcc):
                for k in range(len(power_spectrum)):
                    mel_filters[m, k] = np.exp(-((k - m * len(power_spectrum) / n_mfcc) ** 2) / 
                                         (2 * (len(power_spectrum) / (2 * n_mfcc)) ** 2))
            
            mel_spectrum = np.dot(mel_filters, power_spectrum)
            mel_spectrum = np.log(mel_spectrum + 1e-10)
            
            # DCT
            mfcc = dct(mel_spectrum)[:n_mfcc]
            frames.append(mfcc)
        
        frames = np.array(frames)
        
        # 简化为13维特征（取平均）
        if len(frames) > 0:
            mfcc_feature = np.mean(frames, axis=0)
        else:
            mfcc_feature = np.zeros(n_mfcc)
        
        return mfcc_feature
    
    def _wiener_filter(self, audio_data: np.ndarray) -> np.ndarray:
        """维纳滤波（简化版）"""
        from scipy.signal import wiener
        
        # 分块处理（简化版）
        filtered = np.zeros_like(audio_data)
        block_size = 256
        
        for i in range(0, len(audio_data), block_size):
            block = audio_data[i:i + block_size]
            if len(block) < block_size:
                block = np.pad(block, (0, block_size - len(block)), 'constant')
            
            # 估算噪声功率
            noise_power = np.var(block[-64:])  # 使用尾部估算噪声
            
            if noise_power < 1e-10:
                filtered[i:i + block_size] = block
            else:
                # 简化版维纳滤波
                signal_power = np.mean(block ** 2)
                wiener_gain = signal_power / (signal_power + noise_power)
                filtered[i:i + block_size] = block * wiener_gain
        
        return filtered
    
    def _calculate_clarity(self, image: np.ndarray) -> float:
        """计算清晰度（使用Laplacian方差）"""
        laplacian_var = cv2.Laplacian(image, cv2.CV_64F).var()
        return np.tanh(laplacian_var / 1000.0)  # 归一化到[0,1]
    
    def _calculate_edge_integrity(self, edges: np.ndarray) -> float:
        """计算边缘完整性（边缘像素比例）"""
        edge_pixels = np.sum(edges > 0)
        total_pixels = edges.size
        return min(edge_pixels / (total_pixels * 0.1), 1.0)
    
    def _calculate_texture_entropy(self, image: np.ndarray) -> float:
        """计算纹理熵值"""
        from scipy.stats import entropy
        return entropy(image.ravel()) / 8.0  # 归一化
    
    def _calculate_contrast(self, image: np.ndarray) -> float:
        """计算对比度（标准差）"""
        contrast = np.std(image)
        return min(contrast / 64.0, 1.0)
    
    def _calculate_spectral_snr(self, spectrogram: np.ndarray) -> float:
        """计算频谱信噪比"""
        signal_power = np.mean(spectrogram ** 2)
        noise_floor = np.percentile(spectrogram, 10)
        noise_power = noise_floor ** 2
        snr = 10 * np.log10(signal_power / (noise_power + 1e-10))
        return min(snr / 30.0, 1.0)
    
    def _calculate_kurtosis(self, mfcc: np.ndarray) -> float:
        """计算MFCC峰度"""
        from scipy.stats import kurtosis
        return min(abs(kurtosis(mfcc)) / 10.0, 1.0)
    
    def _calculate_noise_reduction(self, original: np.ndarray, filtered: np.ndarray) -> float:
        """计算噪声抑制率"""
        noise_original = np.var(original[-1000:])
        noise_filtered = np.var(filtered[-1000:])
        reduction = (noise_original - noise_filtered) / (noise_original + 1e-10)
        return max(0.0, min(reduction, 1.0))

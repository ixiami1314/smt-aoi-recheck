import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from typing import Optional, List

from app.utils.logger import logger


class FeatureExtractor:
    """基于ResNet50的特征提取器"""

    def __init__(self, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"FeatureExtractor 初始化，设备: {self.device}")

        # 加载预训练ResNet50
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)

        # 移除最后的全连接层，保留特征提取部分
        self.model = nn.Sequential(*list(resnet.children())[:-1])
        self.model.to(self.device)
        self.model.eval()

        # 图像预处理
        self.preprocess = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])

    def extract(self, image_path: str) -> np.ndarray:
        """提取图像特征向量

        Args:
            image_path: 图像路径

        Returns:
            2048维特征向量（已L2归一化）
        """
        # 加载图像
        img = Image.open(image_path).convert("RGB")

        # 预处理
        img_tensor = self.preprocess(img).unsqueeze(0).to(self.device)

        # 提取特征
        with torch.no_grad():
            features = self.model(img_tensor)

        # 展平并转为numpy
        features = features.squeeze().cpu().numpy()

        # L2归一化
        norm = np.linalg.norm(features)
        if norm > 0:
            features = features / norm

        return features

    def extract_batch(self, image_paths: List[str]) -> np.ndarray:
        """批量提取特征

        Args:
            image_paths: 图像路径列表

        Returns:
            N x 2048 特征矩阵
        """
        features = []
        for path in image_paths:
            feat = self.extract(path)
            features.append(feat)
        return np.array(features)

    @staticmethod
    def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
        """计算余弦相似度（向量已归一化，直接点积即可）"""
        return float(np.dot(vec1, vec2))


# 全局特征提取器实例
_extractor: Optional[FeatureExtractor] = None


def get_extractor() -> FeatureExtractor:
    """获取全局特征提取器实例"""
    global _extractor
    if _extractor is None:
        _extractor = FeatureExtractor()
    return _extractor

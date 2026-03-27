import numpy as np
import torch
import torch.nn as nn
from typing import Optional, List

from app.utils.logger import logger

# 尝试导入 ultralytics
ULTRALYTICS_AVAILABLE = True
try:
    from ultralytics import YOLO
except ImportError:
    ULTRALYTICS_AVAILABLE = False
    logger.warning("ultralytics 未安装，YOLO特征提取不可用")


class YOLOFeatureExtractor:
    """基于YOLO的特征提取器

    使用训练好的YOLO分类模型提取特征向量。
    特征来自分类头之前的最后一层。
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = model_path
        self.model = None
        self.feature_dim = None

        if model_path and ULTRALYTICS_AVAILABLE:
            self._load_model(model_path)
        else:
            logger.info(f"YOLOFeatureExtractor 初始化，设备: {self.device}, 模型: 待加载")

    def _load_model(self, model_path: str):
        """加载YOLO模型"""
        logger.info(f"加载YOLO模型: {model_path}")
        self.model = YOLO(model_path)
        self.model.to(self.device)
        self.model.eval()

        # 获取模型信息
        # YOLO分类模型的特征维度取决于模型结构
        # 我们需要通过一次前向传播来确定
        self._determine_feature_dim()
        logger.info(f"YOLO模型加载完成, 特征维度: {self.feature_dim}")

    def _determine_feature_dim(self):
        """确定特征维度"""
        # 创建一个假的输入来确定特征维度
        with torch.no_grad():
            # YOLO分类模型默认输入大小
            dummy_input = torch.zeros(1, 3, 224, 224).to(self.device)

            # 获取模型输出
            # YOLO分类模型的输出包含probs
            try:
                result = self.model(dummy_input)
                if hasattr(result[0], 'probs'):
                    # 特征维度 = 分类头之前的维度
                    # 对于YOLOv8n-cls，通常是512
                    self.feature_dim = 512  # 默认值，可能需要调整
            except Exception as e:
                logger.warning(f"无法确定特征维度: {e}")
                self.feature_dim = 512

    def load_model(self, model_path: str):
        """加载模型（延迟加载）"""
        if not ULTRALYTICS_AVAILABLE:
            raise RuntimeError("ultralytics 未安装")
        self._load_model(model_path)

    def extract(self, image_path: str) -> np.ndarray:
        """提取图像特征向量

        Args:
            image_path: 图像路径

        Returns:
            特征向量（已L2归一化）
        """
        if self.model is None:
            raise ValueError("模型未加载，请先调用 load_model() 或初始化时指定 model_path")

        with torch.no_grad():
            # YOLO推理
            result = self.model(image_path, verbose=False)[0]

            # 获取特征
            # YOLO分类模型的特征在分类之前
            # 我们需要从模型的backbone提取特征
            features = self._extract_features_from_model(image_path)

        # L2归一化
        norm = np.linalg.norm(features)
        if norm > 0:
            features = features / norm

        return features

    def _extract_features_from_model(self, image_path: str) -> np.ndarray:
        """从YOLO模型提取特征

        使用模型的backbone提取特征，不使用分类头。
        """
        from PIL import Image
        import torchvision.transforms as transforms

        # 预处理图像
        preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        img = Image.open(image_path).convert("RGB")
        img_tensor = preprocess(img).unsqueeze(0).to(self.device)

        # 获取backbone特征
        with torch.no_grad():
            # 访问模型的backbone部分
            # YOLO分类模型结构: model.model 是 nn.Sequential
            # 最后几层通常是池化和分类头，我们需要在这之前提取特征

            # 方案1: 使用forward_features方法（如果存在）
            if hasattr(self.model.model, 'forward_features'):
                features = self.model.model.forward_features(img_tensor)
            else:
                # 方案2: 手动提取
                # 遍历模型的层，在分类头之前提取特征
                x = img_tensor
                features = None

                # YOLOv8分类模型结构
                for i, module in enumerate(self.model.model.children()):
                    x = module(x)
                    # 倒数第2或第3层通常是特征层
                    # GlobalPool 和 Classify 是最后两层
                    if i == len(list(self.model.model.children())) - 2:
                        features = x
                        break

                if features is None:
                    features = x

            # 展平特征
            features = features.squeeze().cpu().numpy()

        return features

    def extract_batch(self, image_paths: List[str]) -> np.ndarray:
        """批量提取特征"""
        features = []
        for path in image_paths:
            feat = self.extract(path)
            features.append(feat)
        return np.array(features)

    @staticmethod
    def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
        """计算余弦相似度"""
        return float(np.dot(vec1, vec2))


class ResNetFeatureExtractor:
    """基于ResNet50的特征提取器（备用方案）"""

    def __init__(self, device: Optional[str] = None):
        from torchvision import models, transforms

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"ResNetFeatureExtractor 初始化，设备: {self.device}")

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
        """提取图像特征向量"""
        from PIL import Image

        img = Image.open(image_path).convert("RGB")
        img_tensor = self.preprocess(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            features = self.model(img_tensor)

        features = features.squeeze().cpu().numpy()

        # L2归一化
        norm = np.linalg.norm(features)
        if norm > 0:
            features = features / norm

        return features

    def extract_batch(self, image_paths: List[str]) -> np.ndarray:
        """批量提取特征"""
        features = []
        for path in image_paths:
            feat = self.extract(path)
            features.append(feat)
        return np.array(features)

    @staticmethod
    def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
        """计算余弦相似度"""
        return float(np.dot(vec1, vec2))


# 全局特征提取器实例
_extractor: Optional[YOLOFeatureExtractor] = None


def get_extractor(model_path: Optional[str] = None) -> YOLOFeatureExtractor:
    """获取全局特征提取器实例

    Args:
        model_path: YOLO模型路径。如果为None，返回一个未初始化的提取器，
                   需要后续调用 load_model() 加载模型。

    Returns:
        YOLOFeatureExtractor 实例
    """
    global _extractor
    if _extractor is None:
        _extractor = YOLOFeatureExtractor(model_path=model_path)
    elif model_path and _extractor.model_path != model_path:
        # 如果提供了新的模型路径，重新加载
        _extractor._load_model(model_path)
    return _extractor


def get_resnet_extractor() -> ResNetFeatureExtractor:
    """获取ResNet特征提取器（备用方案）"""
    return ResNetFeatureExtractor()

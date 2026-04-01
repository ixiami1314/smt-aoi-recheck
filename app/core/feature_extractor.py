import numpy as np
import torch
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
        self.model_path = model_path
        logger.info(f"YOLO模型加载完成")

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

        features = self._extract_features_from_model(image_path)

        # 展平
        if features.ndim > 1:
            features = features.reshape(-1)

        # L2归一化
        norm = np.linalg.norm(features)
        if norm > 0:
            features = features / norm

        return features

    def _extract_features_from_model(self, image_path: str) -> np.ndarray:
        """从YOLO模型提取特征

        通过手动遍历模型层，在分类头之前的backbone最后一层截取特征向量。
        YOLOv8分类模型结构:
          model.model (ClassificationModel)
            └─ children()[0] (nn.Sequential)
                ├─ [0-7] Conv/C2f backbone layers
                ├─ [8] C2f (最后一个backbone层, 输出 [B, 256, 7, 7])
                └─ [9] Classify (分类头, 输出分类结果)
        我们在 sublayer[8] 截取 backbone 特征。
        """
        from PIL import Image
        import torchvision.transforms as transforms

        # 预处理图像 - 仅 resize 和 to_tensor (0-1范围)
        # YOLO内部会自动处理归一化, 不需要额外的ImageNet normalize
        preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])

        img = Image.open(image_path).convert("RGB")
        img_tensor = preprocess(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            features = None

            def hook_fn(module, input, output):
                nonlocal features
                features = output

            try:
                # YOLOv8分类模型: model.model → children()[0] 是 nn.Sequential
                # Sequential 内包含 10 个子层, sublayer[8] 是最后一个 C2f backbone 层
                inner_model = self.model.model
                top_children = list(inner_model.children())

                if len(top_children) == 1:
                    # 标准 YOLOv8 结构: 外层只有 Sequential
                    seq = top_children[0]
                    sublayers = list(seq.children())
                    # 倒数第二个子层是 backbone 最后一层 (C2f)
                    target = sublayers[-2]
                else:
                    # 降级: 取倒数第二个子层
                    target = top_children[-2]

                logger.debug(f"Hook目标层: {type(target).__name__}")
                hook_handle = target.register_forward_hook(hook_fn)
                _ = self.model(img_tensor)
                hook_handle.remove()
            except Exception as e:
                logger.warning(f"Hook方式提取特征失败: {e}，尝试手动遍历")
                # 降级方案: 手动逐层前向传播到backbone最后一层
                x = img_tensor
                inner_model = self.model.model
                top_children = list(inner_model.children())
                if len(top_children) == 1:
                    sublayers = list(top_children[0].children())
                    for layer in sublayers[:-1]:  # 排除 Classify 层
                        x = layer(x)
                else:
                    for layer in top_children[:-1]:
                        x = layer(x)
                features = x

            # 转为 numpy
            if isinstance(features, torch.Tensor):
                features = features.detach().cpu().numpy().flatten()
            elif isinstance(features, (tuple, list)):
                features = features[0]
                if isinstance(features, torch.Tensor):
                    features = features.detach().cpu().numpy().flatten()
                else:
                    features = np.array(features).flatten()
            else:
                features = np.array(features).flatten()

        return features

# 全局特征提取器实例
_extractor: Optional[YOLOFeatureExtractor] = None


def get_extractor(model_path: Optional[str] = None) -> YOLOFeatureExtractor:
    """获取全局特征提取器实例

    Args:
        model_path: YOLO模型路径。如果为None，返回一个未初始化的提取器，
                   送要后续调用 load_model() 加载模型。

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

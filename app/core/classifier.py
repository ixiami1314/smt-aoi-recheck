import time
from pathlib import Path
from typing import Optional, Dict, Any, List
from collections import OrderedDict

import torch
from ultralytics import YOLO

from app.utils.logger import logger


class YOLOClassifier:
    """YOLO分类器封装"""

    def __init__(
        self,
        model_path: str,
        device: Optional[str] = None,
    ):
        self.model_path = model_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.class_names = ["NG", "OK"]  # 默认类别

    def load(self):
        """加载模型"""
        if self.model is None:
            logger.info(f"加载模型: {self.model_path}")
            self.model = YOLO(self.model_path)
            self.model.to(self.device)
            # 更新类别名称
            if hasattr(self.model, "names"):
                self.class_names = list(self.model.names.values())

    def unload(self):
        """卸载模型释放显存"""
        if self.model is not None:
            del self.model
            self.model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info(f"卸载模型: {self.model_path}")

    def predict(
        self,
        image_path: str,
        conf_threshold: float = 0.5,
    ) -> Dict[str, Any]:
        """执行推理

        Args:
            image_path: 图像路径
            conf_threshold: 置信度阈值

        Returns:
            预测结果字典
        """
        self.load()

        start_time = time.time()

        # 执行推理
        results = self.model(image_path, verbose=False)

        # 解析结果
        result = results[0]
        probs = result.probs

        # 获取概率分布
        probabilities = {
            self.class_names[i]: float(probs.data[i])
            for i in range(len(self.class_names))
        }

        # 获取预测类别和置信度
        pred_idx = probs.top1
        prediction = self.class_names[pred_idx]
        confidence = float(probs.top1conf)

        inference_time = (time.time() - start_time) * 1000  # ms

        return {
            "prediction": prediction,
            "confidence": confidence,
            "probabilities": probabilities,
            "inference_time_ms": round(inference_time, 2),
        }

    def predict_batch(
        self,
        image_paths: List[str],
        conf_threshold: float = 0.5,
    ) -> List[Dict[str, Any]]:
        """批量推理"""
        return [self.predict(p, conf_threshold) for p in image_paths]


class ModelManager:
    """模型管理器 - 管理多个模型的加载/卸载"""

    def __init__(self, max_models: int = 5):
        self.max_models = max_models
        self.models: OrderedDict[str, YOLOClassifier] = OrderedDict()

    def get_model(
        self,
        group_type: str,
        group_id: str,
        model_path: str,
    ) -> YOLOClassifier:
        """获取模型（如未加载则加载）"""
        key = f"{group_type}_{group_id}"

        if key in self.models:
            # 移到末尾（LRU）
            self.models.move_to_end(key)
            return self.models[key]

        # 检查是否需要卸载旧模型
        while len(self.models) >= self.max_models:
            oldest_key = next(iter(self.models))
            self.models[oldest_key].unload()
            del self.models[oldest_key]
            logger.info(f"LRU卸载模型: {oldest_key}")

        # 加载新模型
        classifier = YOLOClassifier(model_path)
        classifier.load()
        self.models[key] = classifier

        return classifier

    def unload_model(self, group_type: str, group_id: str) -> bool:
        """卸载指定模型"""
        key = f"{group_type}_{group_id}"

        if key in self.models:
            self.models[key].unload()
            del self.models[key]
            return True
        return False

    def list_loaded(self) -> List[str]:
        """列出已加载的模型"""
        return list(self.models.keys())


# 全局模型管理器
_manager: Optional[ModelManager] = None


def get_model_manager(max_models: int = 5) -> ModelManager:
    """获取全局模型管理器"""
    global _manager
    if _manager is None:
        _manager = ModelManager(max_models)
    return _manager

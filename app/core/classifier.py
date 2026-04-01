import time
from pathlib import Path
from typing import Optional, Dict, Any, List
from collections import OrderedDict

import torch
from ultralytics import YOLO

from app.core.engine import InferenceEngine
from app.utils.logger import logger


class YOLOClassifier(InferenceEngine):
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

    @property
    def engine_type(self) -> str:
        return "classification"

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
    """统一的模型缓存管理，支持分类和检测引擎"""

    def __init__(self, max_models: int = 5):
        self.max_models = max_models
        self._engines: OrderedDict[str, InferenceEngine] = OrderedDict()

    def get_engine(
        self,
        model_key: str,
        model_path: str,
        engine_type: str = "classification",
    ) -> InferenceEngine:
        """获取引擎（如未加载则加载）"""
        if model_key in self._engines:
            self._engines.move_to_end(model_key)
            return self._engines[model_key]

        # LRU 淘汰
        while len(self._engines) >= self.max_models:
            oldest_key = next(iter(self._engines))
            self._engines[oldest_key].unload()
            del self._engines[oldest_key]
            logger.info(f"LRU卸载引擎: {oldest_key}")

        # 根据类型创建引擎
        if engine_type == "detection":
            from app.core.detector import YOLODetector
            engine = YOLODetector(model_path)
        else:
            engine = YOLOClassifier(model_path)
        engine.load()
        self._engines[model_key] = engine

        return engine

    def load_engine(
        self,
        model_key: str,
        model_path: str,
        engine_type: str = "classification",
    ) -> InferenceEngine:
        """显式加载引擎"""
        if model_key in self._engines:
            self._engines.move_to_end(model_key)
            return self._engines[model_key]
        return self.get_engine(model_key, model_path, engine_type)

    def unload_engine(self, model_key: str) -> bool:
        """卸载指定引擎"""
        if model_key in self._engines:
            self._engines[model_key].unload()
            del self._engines[model_key]
            return True
        return False

    def list_loaded(self) -> List[str]:
        """列出已加载的引擎"""
        return list(self._engines.keys())

    # 保留旧接口兼容性（逐步废弃）
    def get_model(self, group_type: str, group_id: str, model_path: str) -> "YOLOClassifier":
        """兼容旧接口"""
        key = f"{group_type}_{group_id}"
        return self.get_engine(key, model_path, "classification")

    def unload_model(self, group_type: str, group_id: str) -> bool:
        """兼容旧接口"""
        key = f"{group_type}_{group_id}"
        return self.unload_engine(key)


# 全局模型管理器
_manager: Optional[ModelManager] = None


def get_model_manager(max_models: int = 5) -> ModelManager:
    """获取全局模型管理器"""
    global _manager
    if _manager is None:
        _manager = ModelManager(max_models)
    return _manager

import time
from typing import Optional, Dict, Any, List

import torch
from ultralytics import YOLO

from app.core.engine import InferenceEngine
from app.utils.logger import logger


class YOLODetector(InferenceEngine):
    """YOLO 目标检测引擎"""

    def __init__(self, model_path: str, device: Optional[str] = None):
        self.model_path = model_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.class_names: List[str] = []

    @property
    def engine_type(self) -> str:
        return "detection"

    def load(self, model_path: str = None) -> None:
        """加载检测模型"""
        path = model_path or self.model_path
        if self.model is None:
            logger.info(f"加载检测模型: {path}")
            self.model = YOLO(path)
            self.model.to(self.device)
            if hasattr(self.model, "names"):
                self.class_names = list(self.model.names.values())

    def unload(self) -> None:
        """卸载检测模型"""
        if self.model is not None:
            del self.model
            self.model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info(f"卸载检测模型: {self.model_path}")

    def predict(self, image_path: str, conf_threshold: float = 0.25) -> Dict[str, Any]:
        """执行检测推理"""
        self.load()

        start_time = time.time()
        results = self.model(image_path, verbose=False, conf=conf_threshold)
        elapsed = (time.time() - start_time) * 1000

        result = results[0]
        detections = []

        if result.boxes is not None:
            boxes = result.boxes
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i])
                conf = float(boxes.conf[i])
                bbox = boxes.xyxy[i].cpu().tolist()
                class_name = self.class_names[cls_id] if cls_id < len(self.class_names) else str(cls_id)

                detections.append({
                    "class": class_name,
                    "confidence": round(conf, 4),
                    "bbox": [round(v, 1) for v in bbox],
                })

        return {
            "detections": detections,
            "inference_time_ms": round(elapsed, 2),
        }

    def predict_batch(self, image_paths: List[str], conf_threshold: float = 0.25) -> List[Dict[str, Any]]:
        """批量检测推理"""
        return [self.predict(p, conf_threshold) for p in image_paths]

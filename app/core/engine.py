from abc import ABC, abstractmethod
from typing import Any, Dict, List


class InferenceEngine(ABC):
    """推理引擎基类，分类和检测共用此接口"""

    @abstractmethod
    def load(self, model_path: str) -> None:
        """加载模型到内存/GPU"""

    @abstractmethod
    def unload(self) -> None:
        """释放模型，回收显存"""

    @abstractmethod
    def predict(self, image_path: str) -> Dict[str, Any]:
        """单张推理，返回引擎特定的结果字典"""

    @abstractmethod
    def predict_batch(self, image_paths: List[str]) -> List[Dict[str, Any]]:
        """批量推理"""

    @property
    @abstractmethod
    def engine_type(self) -> str:
        """引擎类型标识：'classification' 或 'detection'"""

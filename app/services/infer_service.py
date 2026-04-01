from pathlib import Path
from typing import Optional, List, Dict, Any
import time

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db_models import Model, ModelVersion, ImageRecordNew
from app.core.classifier import get_model_manager
from app.config import settings
from app.utils.logger import logger, log_inference_event
from app.middleware.metrics import inference_metrics


class InferService:
    """推理服务（新版）"""

    def __init__(self, db: AsyncSession):
        self.db = db
        self.model_manager = get_model_manager(settings.max_gpu_models)

    async def predict(
        self,
        model_id: int,
        image_path: str,
    ) -> Dict[str, Any]:
        """单张图片推理

        Args:
            model_id: 模型ID
            image_path: 图片路径

        Returns:
            推理结果
        """
        start_time = time.time()

        # 获取模型和激活版本
        model, version = await self._get_active_version(model_id)

        if not version:
            raise ValueError(f"模型无激活版本，请先激活一个版本: model_id={model_id}")

        if not version.is_loaded:
            raise ValueError(f"版本未加载，请先加载版本: version_id={version.id}")

        if not version.file_path:
            raise ValueError(f"版本模型文件不存在: version_id={version.id}")

        # 根据模型类型获取对应引擎
        engine_type = getattr(model, 'model_type', 'classification') or 'classification'
        model_key = f"{model.name}_v{version.version}"
        engine = self.model_manager.get_engine(model_key, version.file_path, engine_type)

        # 推理
        result = engine.predict(image_path)

        duration = (time.time() - start_time) * 1000

        # 添加模型信息
        result["model_id"] = model_id
        result["model_name"] = model.name
        result["model_type"] = engine_type
        result["version"] = version.version
        result["inference_time_ms"] = round(duration, 2)

        # 记录日志
        log_inference_event(
            model_id=model_id,
            image=Path(image_path).name,
            prediction=result.get("prediction", ""),
            confidence=result.get("confidence", 0),
            mode=engine_type,
            duration_ms=duration,
        )

        # 记录推理指标
        inference_metrics.record_inference(duration, success=True)

        return result

    async def predict_batch(
        self,
        model_id: int,
        image_paths: List[str],
    ) -> List[Dict[str, Any]]:
        """批量推理

        Args:
            model_id: 模型ID
            image_paths: 图片路径列表

        Returns:
            推理结果列表
        """
        results = []
        for path in image_paths:
            try:
                result = await self.predict(model_id, path)
                results.append(result)
            except Exception as e:
                results.append({
                    "image_path": path,
                    "error": str(e),
                })
        return results

    async def get_infer_status(self, model_id: int) -> Dict[str, Any]:
        """获取模型推理状态

        Args:
            model_id: 模型ID

        Returns:
            推理状态信息
        """
        model = await self._get_model(model_id)
        if not model:
            raise ValueError(f"模型不存在: {model_id}")

        active_version = None
        if model.active_version_id:
            version = await self._get_version(model.active_version_id)
            if version:
                active_version = {
                    "id": version.id,
                    "version": version.version,
                    "status": version.status,
                    "is_loaded": bool(version.is_loaded),
                    "trained_at": version.trained_at,
                }

        # 获取版本列表
        versions = await self._list_versions(model_id)

        return {
            "model_id": model_id,
            "model_name": model.name,
            "model_type": model.type,
            "active_version": active_version,
            "available_versions": len(versions),
            "loaded_versions": sum(1 for v in versions if v.is_loaded),
        }

    async def _get_model(self, model_id: int) -> Optional[Model]:
        stmt = select(Model).where(Model.id == model_id)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def _get_version(self, version_id: int) -> Optional[ModelVersion]:
        stmt = select(ModelVersion).where(ModelVersion.id == version_id)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def _get_active_version(self, model_id: int) -> tuple[Optional[Model], Optional[ModelVersion]]:
        """获取模型和激活版本"""
        model = await self._get_model(model_id)
        if not model or not model.active_version_id:
            return model, None

        version = await self._get_version(model.active_version_id)
        return model, version

    async def _list_versions(self, model_id: int) -> List[ModelVersion]:
        stmt = (
            select(ModelVersion)
            .where(ModelVersion.model_id == model_id)
            .order_by(ModelVersion.version.desc())
        )
        result = await self.db.execute(stmt)
        return list(result.scalars().all())

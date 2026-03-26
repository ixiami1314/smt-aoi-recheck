from pathlib import Path
from typing import Optional, List, Dict, Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db_models import ModelRecord, ImageRecord
from app.models.schemas import GroupType
from app.core.classifier import get_model_manager
from app.config import settings
from app.utils.logger import logger


class InferService:
    """推理服务"""

    def __init__(self, db: AsyncSession):
        self.db = db
        self.model_manager = get_model_manager(settings.max_gpu_models)

    async def predict(
        self,
        image_path: str,
        group_type: GroupType,
        group_id: str,
        include_similar: bool = False,
    ) -> Dict[str, Any]:
        """单张图片推理"""
        # 获取模型路径
        model_record = await self._get_active_model(group_type, group_id)

        if not model_record:
            raise ValueError(f"未找到模型: {group_type}/{group_id}")

        # 加载模型并推理
        classifier = self.model_manager.get_model(
            group_type.value,
            group_id,
            model_record.file_path,
        )

        result = classifier.predict(image_path)

        # 添加模型信息
        result["model_version"] = model_record.version
        result["group_type"] = group_type.value
        result["group_id"] = group_id

        # 添加相似案例
        if include_similar:
            result["similar_cases"] = await self._get_similar_cases(
                image_path, group_type, group_id
            )

        return result

    async def _get_similar_cases(
        self,
        image_path: str,
        group_type: GroupType,
        group_id: str,
    ) -> List[Dict[str, Any]]:
        """获取相似案例"""
        import json
        import numpy as np
        from app.core.feature_extractor import get_extractor, FeatureExtractor

        filename = Path(image_path).name
        stmt = select(ImageRecord).where(ImageRecord.filename == filename)
        img_record = await self.db.execute(stmt)
        img_record = img_record.scalar_one_or_none()

        if not img_record or not img_record.feature_vector:
            return []

        query_vec = np.array(json.loads(img_record.feature_vector))

        # 查找相似图片
        similar_stmt = (
            select(ImageRecord)
            .where(
                ImageRecord.group_type == group_type.value,
                ImageRecord.group_id == group_id,
                ImageRecord.feature_vector.isnot(None),
            )
            .limit(10)
        )
        similar_result = await self.db.execute(similar_stmt)
        similar_records = similar_result.scalars().all()

        similar_cases = []
        for r in similar_records:
            if r.id == img_record.id:
                continue
            vec = np.array(json.loads(r.feature_vector))
            sim = FeatureExtractor.cosine_similarity(query_vec, vec)
            similar_cases.append({
                "image": r.filename,
                "label": r.label,
                "similarity": round(sim, 4),
            })

        similar_cases.sort(key=lambda x: x["similarity"], reverse=True)
        return similar_cases[:3]

    async def predict_batch(
        self,
        image_paths: List[str],
        group_type: GroupType,
        group_id: str,
    ) -> List[Dict[str, Any]]:
        """批量推理"""
        results = []
        for path in image_paths:
            try:
                result = await self.predict(path, group_type, group_id)
                results.append(result)
            except Exception as e:
                results.append({
                    "image_path": path,
                    "error": str(e),
                })
        return results

    async def list_models(self) -> List[Dict[str, Any]]:
        """列出所有可用模型"""
        stmt = select(ModelRecord).where(ModelRecord.is_active == 1)
        result = await self.db.execute(stmt)
        records = result.scalars().all()

        return [
            {
                "id": r.id,
                "group_type": r.group_type,
                "group_id": r.group_id,
                "version": r.version,
                "accuracy": r.accuracy,
                "created_at": r.created_at,
            }
            for r in records
        ]

    async def get_model_info(
        self,
        group_type: GroupType,
        group_id: str,
    ) -> Optional[Dict[str, Any]]:
        """获取指定组的模型信息"""
        record = await self._get_active_model(group_type, group_id)

        if not record:
            return None

        import json
        return {
            "group_type": record.group_type,
            "group_id": record.group_id,
            "version": record.version,
            "file_path": record.file_path,
            "config": json.loads(record.config) if record.config else {},
            "metrics": json.loads(record.metrics) if record.metrics else {},
            "accuracy": record.accuracy,
            "created_at": record.created_at,
        }

    async def load_model(
        self,
        group_type: GroupType,
        group_id: str,
    ) -> bool:
        """预加载模型到GPU"""
        record = await self._get_active_model(group_type, group_id)

        if not record:
            return False

        self.model_manager.get_model(
            group_type.value,
            group_id,
            record.file_path,
        )
        return True

    async def unload_model(
        self,
        group_type: GroupType,
        group_id: str,
    ) -> bool:
        """卸载模型释放显存"""
        return self.model_manager.unload_model(group_type.value, group_id)

    async def _get_active_model(
        self,
        group_type: GroupType,
        group_id: str,
    ) -> Optional[ModelRecord]:
        """获取激活的模型"""
        stmt = (
            select(ModelRecord)
            .where(
                ModelRecord.group_type == group_type.value,
                ModelRecord.group_id == group_id,
                ModelRecord.is_active == 1,
            )
            .order_by(ModelRecord.created_at.desc())
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

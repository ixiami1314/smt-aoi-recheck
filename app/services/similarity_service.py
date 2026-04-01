import json
from typing import Optional, List, Dict, Any

from pathlib import Path

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
import numpy as np

from app.models.db_models import ImageRecordNew, Model, ModelVersion
from app.core.feature_extractor import get_extractor
from app.config import settings
from app.utils.logger import logger


class SimilarityService:
    """相似度服务（新版）"""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def _get_yolo_model_path(self, model_id: int) -> Optional[str]:
        """获取模型激活版本的YOLO模型文件路径"""
        stmt = select(Model).where(Model.id == model_id)
        result = await self.db.execute(stmt)
        model = result.scalar_one_or_none()
        if not model or not model.active_version_id:
            return None

        stmt = select(ModelVersion).where(ModelVersion.id == model.active_version_id)
        result = await self.db.execute(stmt)
        version = result.scalar_one_or_none()
        if not version or not version.file_path:
            return None

        return version.file_path

    async def extract_features(self, model_id: int) -> Dict[str, Any]:
        """提取模型下所有图片的特征"""
        # 验证模型存在
        stmt = select(Model).where(Model.id == model_id)
        result = await self.db.execute(stmt)
        model = result.scalar_one_or_none()

        if not model:
            raise ValueError(f"模型不存在: {model_id}")

        # 获取无特征的图片
        stmt = select(ImageRecordNew).where(
            ImageRecordNew.model_id == model_id,
            ImageRecordNew.feature_vector.is_(None),
        )
        result = await self.db.execute(stmt)
        images = result.scalars().all()

        if not images:
            return {"model_id": model_id, "extracted": 0, "message": "所有图片已有特征"}

        # 获取YOLO模型路径
        yolo_model_path = await self._get_yolo_model_path(model_id)
        extractor = get_extractor(yolo_model_path)

        if not extractor or extractor.model is None:
            return {"model_id": model_id, "extracted": 0, "message": "未找到可用的YOLO模型"}

        extracted = 0
        errors = []

        for img in images:
            try:
                features = extractor.extract(img.file_path)
                img.feature_vector = json.dumps(features)
                extracted += 1
            except Exception as e:
                errors.append(f"{img.file_path}: {str(e)}")

        await self.db.commit()
        logger.info(f"特征提取完成: model_id={model_id}, extracted={extracted}")

        return {"model_id": model_id, "extracted": extracted, "errors": errors}

    async def search_similar(
        self,
        image_id: int,
        top_k: int = 10,
    ) -> Dict[str, Any]:
        """搜索相似图片"""
        # 获取查询图片
        stmt = select(ImageRecordNew).where(ImageRecordNew.id == image_id)
        result = await self.db.execute(stmt)
        query_image = result.scalar_one_or_none()

        if not query_image:
            raise ValueError(f"图片不存在: {image_id}")

        if not query_image.feature_vector:
            # 提取特征
            yolo_model_path = await self._get_yolo_model_path(query_image.model_id)
            extractor = get_extractor(yolo_model_path)
            features = extractor.extract(query_image.file_path)
            query_image.feature_vector = json.dumps(features)
            await self.db.commit()

        query_vec = np.array(json.loads(query_image.feature_vector))

        # 搜索同模型下的相似图片
        stmt = select(ImageRecordNew).where(
            ImageRecordNew.model_id == query_image.model_id,
            ImageRecordNew.id != image_id,
            ImageRecordNew.feature_vector.isnot(None),
        ).limit(1000)
        result = await self.db.execute(stmt)
        candidates = result.scalars().all()

        similar_images = []
        for c in candidates:
            c_vec = np.array(json.loads(c.feature_vector))
            sim = self._cosine_similarity(query_vec, c_vec)
            similar_images.append({
                "id": c.id,
                "file_path": c.file_path,
                "label": c.label,
                "batch_id": c.batch_id,
                "similarity": round(sim, 4),
            })

        # 按相似度排序
        similar_images.sort(key=lambda x: x["similarity"], reverse=True)
        top_similar = similar_images[:top_k]

        return {
            "query_image": {
                "id": query_image.id,
                "file_path": query_image.file_path,
                "label": query_image.label,
            },
            "similar_images": top_similar,
            "total_candidates": len(candidates),
        }

    async def compare_images(
        self,
        image_id_1: int,
        image_id_2: int,
    ) -> Dict[str, Any]:
        """比较两张图片相似度"""
        # 获取图片
        stmt = select(ImageRecordNew).where(ImageRecordNew.id == image_id_1)
        result = await self.db.execute(stmt)
        image1 = result.scalar_one_or_none()

        stmt = select(ImageRecordNew).where(ImageRecordNew.id == image_id_2)
        result = await self.db.execute(stmt)
        image2 = result.scalar_one_or_none()

        if not image1:
            raise ValueError(f"图片不存在: {image_id_1}")
        if not image2:
            raise ValueError(f"图片不存在: {image_id_2}")

        # 获取YOLO提取器
        yolo_model_path = await self._get_yolo_model_path(image1.model_id)
        extractor = get_extractor(yolo_model_path)

        # 提取特征
        if not image1.feature_vector:
            features = extractor.extract(image1.file_path)
            image1.feature_vector = json.dumps(features)

        if not image2.feature_vector:
            features = extractor.extract(image2.file_path)
            image2.feature_vector = json.dumps(features)

        await self.db.commit()

        vec1 = np.array(json.loads(image1.feature_vector))
        vec2 = np.array(json.loads(image2.feature_vector))

        similarity = self._cosine_similarity(vec1, vec2)

        return {
            "image_1": {"id": image1.id, "file_path": image1.file_path, "label": image1.label},
            "image_2": {"id": image2.id, "file_path": image2.file_path, "label": image2.label},
            "similarity": round(similarity, 4),
        }

    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """计算余弦相似度"""
        dot = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(dot / (norm1 * norm2))

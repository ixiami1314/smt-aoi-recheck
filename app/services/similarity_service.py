import json
import numpy as np
from typing import Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db_models import ImageRecord
from app.core.feature_extractor import FeatureExtractor, get_extractor
from app.models.schemas import GroupType
from app.utils.logger import logger


# 尝试导入sklearn
SKLEARN_AVAILABLE = True
try:
    from sklearn.cluster import KMeans
    from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine_similarity
except ImportError:
    SKLEARN_AVAILABLE = False
    logger.warning("scikit-learn 未安装，聚类功能不可用")


class SimilarityService:
    """相似度服务"""

    def __init__(self, db: AsyncSession):
        self.db = db
        self.extractor = get_extractor()

    async def extract_features(self, image_id: int) -> dict:
        """提取单张图片特征"""
        # 获取图片记录
        stmt = select(ImageRecord).where(ImageRecord.id == image_id)
        result = await self.db.execute(stmt)
        record = result.scalar_one_or_none()

        if not record:
            raise ValueError(f"图片不存在: {image_id}")

        # 提取特征
        features = self.extractor.extract(record.file_path)

        # 存储到数据库
        record.feature_vector = json.dumps(features.tolist())
        await self.db.commit()

        return {
            "image_id": image_id,
            "filename": record.filename,
            "feature_dim": len(features),
        }

    async def extract_batch(
        self,
        group_type: GroupType,
        group_id: str,
    ) -> dict:
        """批量提取特征"""
        # 获取图片列表
        stmt = (
            select(ImageRecord)
            .where(
                ImageRecord.group_type == group_type.value,
                ImageRecord.group_id == group_id,
            )
        )
        result = await self.db.execute(stmt)
        records = result.scalars().all()

        extracted = 0
        errors = []

        for record in records:
            try:
                features = self.extractor.extract(record.file_path)
                record.feature_vector = json.dumps(features.tolist())
                extracted += 1
            except Exception as e:
                errors.append(f"{record.filename}: {str(e)}")

        await self.db.commit()

        return {
            "total": len(records),
            "extracted": extracted,
            "errors": errors,
        }

    async def compare(
        self,
        image_id_1: int,
        image_id_2: int,
    ) -> dict:
        """比较两张图片相似度"""
        # 获取特征
        vec1 = await self._get_features(image_id_1)
        vec2 = await self._get_features(image_id_2)

        similarity = FeatureExtractor.cosine_similarity(vec1, vec2)

        return {
            "image_id_1": image_id_1,
            "image_id_2": image_id_2,
            "similarity": round(similarity, 4),
        }

    async def search_similar(
        self,
        image_id: int,
        top_k: int = 10,
        group_type: Optional[GroupType] = None,
        group_id: Optional[str] = None,
    ) -> dict:
        """搜索相似图片"""
        # 获取查询图片特征
        query_vec = await self._get_features(image_id)

        # 获取对比图片
        stmt = select(ImageRecord).where(ImageRecord.feature_vector.isnot(None))
        if group_type:
            stmt = stmt.where(ImageRecord.group_type == group_type.value)
        if group_id:
            stmt = stmt.where(ImageRecord.group_id == group_id)

        result = await self.db.execute(stmt)
        records = result.scalars().all()

        # 计算相似度
        similarities = []
        for record in records:
            if record.id == image_id:
                continue

            vec = np.array(json.loads(record.feature_vector))
            sim = FeatureExtractor.cosine_similarity(query_vec, vec)
            similarities.append({
                "image_id": record.id,
                "filename": record.filename,
                "label": record.label,
                "similarity": round(sim, 4),
            })

        # 排序取Top-K
        similarities.sort(key=lambda x: x["similarity"], reverse=True)
        top_results = similarities[:top_k]

        return {
            "query_image_id": image_id,
            "results": top_results,
        }

    async def detect_outliers(
        self,
        group_type: GroupType,
        group_id: str,
        threshold: float = 0.3,
    ) -> dict:
        """检测异常样本"""
        if not SKLEARN_AVAILABLE:
            return {"outliers": [], "message": "scikit-learn 未安装"}

        # 获取该组所有有特征的图片
        stmt = (
            select(ImageRecord)
            .where(
                ImageRecord.group_type == group_type.value,
                ImageRecord.group_id == group_id,
                ImageRecord.feature_vector.isnot(None),
            )
        )
        result = await self.db.execute(stmt)
        records = result.scalars().all()

        if len(records) < 2:
            return {"outliers": [], "message": "样本数量不足"}

        # 构建特征矩阵
        features = []
        for record in records:
            vec = np.array(json.loads(record.feature_vector))
            features.append(vec)

        features_matrix = np.array(features)

        # 计算两两相似度
        sim_matrix = sklearn_cosine_similarity(features_matrix)

        # 计算每张图片的平均相似度（排除自身）
        outliers = []
        for i, record in enumerate(records):
            sims = np.delete(sim_matrix[i], i)
            avg_sim = np.mean(sims)

            if avg_sim < threshold:
                outliers.append({
                    "image_id": record.id,
                    "filename": record.filename,
                    "label": record.label,
                    "avg_similarity": round(avg_sim, 4),
                })

        return {
            "group_id": group_id,
            "total_samples": len(records),
            "outliers": outliers,
            "threshold": threshold,
        }

    async def cluster(
        self,
        group_type: GroupType,
        group_id: str,
        n_clusters: int = 3,
    ) -> dict:
        """聚类分析"""
        if not SKLEARN_AVAILABLE:
            return {"clusters": {}, "message": "scikit-learn 未安装"}

        # 获取特征
        stmt = (
            select(ImageRecord)
            .where(
                ImageRecord.group_type == group_type.value,
                ImageRecord.group_id == group_id,
                ImageRecord.feature_vector.isnot(None),
            )
        )
        result = await self.db.execute(stmt)
        records = result.scalars().all()

        if len(records) < n_clusters:
            return {"clusters": {}, "message": "样本数量不足"}

        # 构建特征矩阵
        features = []
        for record in records:
            vec = np.array(json.loads(record.feature_vector))
            features.append(vec)

        features_matrix = np.array(features)

        # KMeans聚类
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(features_matrix)

        # 组织结果
        clusters = {str(i): [] for i in range(n_clusters)}
        for i, record in enumerate(records):
            clusters[str(labels[i])].append({
                "image_id": record.id,
                "filename": record.filename,
                "label": record.label,
            })

        return {
            "group_id": group_id,
            "n_clusters": n_clusters,
            "clusters": clusters,
        }

    async def _get_features(self, image_id: int) -> np.ndarray:
        """获取图片特征，如不存在则提取"""
        stmt = select(ImageRecord).where(ImageRecord.id == image_id)
        result = await self.db.execute(stmt)
        record = result.scalar_one_or_none()

        if not record:
            raise ValueError(f"图片不存在: {image_id}")

        if record.feature_vector:
            return np.array(json.loads(record.feature_vector))

        # 提取特征
        features = self.extractor.extract(record.file_path)
        record.feature_vector = json.dumps(features.tolist())
        await self.db.commit()

        return features

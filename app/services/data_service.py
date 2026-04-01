from pathlib import Path
from typing import Optional, List, Dict, Any
from datetime import datetime
import asyncio
import numpy as np

from sqlalchemy import select, func, delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db_models import ImageRecordNew, Model, ModelPrototype
from app.models.schemas import LabelTypeNew
from app.utils.logger import logger


class DataService:
    """数据管理服务（新版）"""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def import_images(
        self,
        model_id: int,
        batch_id: str,
        images: List[dict],
    ) -> dict:
        """批量导入图片

        Args:
            model_id: 模型ID
            batch_id: 批次ID
            images: 图片列表 [{"path": "...", "label": "OK"}, ...]

        Returns:
            {"imported": n, "skipped": m, "errors": [...]}
        """
        # 验证模型存在
        stmt = select(Model).where(Model.id == model_id)
        result = await self.db.execute(stmt)
        model = result.scalar_one_or_none()

        if not model:
            raise ValueError(f"模型不存在: {model_id}")

        imported = 0
        skipped = 0
        errors = []

        for img in images:
            try:
                file_path = img["path"]
                label = img["label"]

                # 标签值转换
                label_value = label.value if hasattr(label, 'value') else label

                # 检查文件是否存在
                if not Path(file_path).exists():
                    errors.append(f"文件不存在: {file_path}")
                    skipped += 1
                    continue

                # 检查是否已存在（同路径）
                existing = await self._get_by_path(file_path)
                if existing:
                    skipped += 1
                    continue

                # 创建记录
                record = ImageRecordNew(
                    model_id=model_id,
                    file_path=file_path,
                    label=label_value,
                    batch_id=batch_id,
                )
                self.db.add(record)
                imported += 1

            except Exception as e:
                errors.append(f"{img.get('path', 'unknown')}: {str(e)}")

        await self.db.commit()
        logger.info(f"导入完成: model_id={model_id}, batch={batch_id}, imported={imported}, skipped={skipped}")

        return {
            "imported": imported,
            "skipped": skipped,
            "errors": errors,
        }

    async def _get_by_path(self, file_path: str) -> Optional[ImageRecordNew]:
        """根据路径获取记录"""
        stmt = select(ImageRecordNew).where(ImageRecordNew.file_path == file_path)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def get_image_by_id(self, image_id: int) -> Optional[ImageRecordNew]:
        """根据ID获取图片"""
        stmt = select(ImageRecordNew).where(ImageRecordNew.id == image_id)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def get_images(
        self,
        model_id: Optional[int] = None,
        label: Optional[LabelTypeNew] = None,
        batch_id: Optional[str] = None,
        skip: int = 0,
        limit: int = 100,
        include_deleted: bool = False,
    ) -> dict:
        """查询图片列表"""
        stmt = select(ImageRecordNew)

        if not include_deleted:
            stmt = stmt.where(ImageRecordNew.is_deleted == False)  # noqa: E712
        if model_id:
            stmt = stmt.where(ImageRecordNew.model_id == model_id)
        if label:
            stmt = stmt.where(ImageRecordNew.label == label.value)
        if batch_id:
            stmt = stmt.where(ImageRecordNew.batch_id == batch_id)

        # 统计总数
        count_stmt = select(func.count()).select_from(stmt.subquery())
        total = await self.db.scalar(count_stmt)

        # 分页
        stmt = stmt.offset(skip).limit(limit).order_by(ImageRecordNew.created_at.desc())
        result = await self.db.execute(stmt)
        records = result.scalars().all()

        return {
            "total": total or 0,
            "items": [
                {
                    "id": r.id,
                    "model_id": r.model_id,
                    "file_path": r.file_path,
                    "label": r.label,
                    "batch_id": r.batch_id,
                    "is_deleted": r.is_deleted or False,
                    "created_at": r.created_at,
                }
                for r in records
            ],
        }

    async def get_batch_ids(self, model_id: int) -> List[str]:
        """获取模型的所有批次ID"""
        stmt = (
            select(ImageRecordNew.batch_id)
            .where(ImageRecordNew.model_id == model_id, ImageRecordNew.is_deleted == False)  # noqa: E712
            .distinct()
            .order_by(ImageRecordNew.batch_id)
        )
        result = await self.db.execute(stmt)
        return [row[0] for row in result.all()]

    async def get_stats(self, model_id: int) -> dict:
        """获取统计数据"""
        base_stmt = select(ImageRecordNew).where(
            ImageRecordNew.model_id == model_id,
            ImageRecordNew.is_deleted == False,  # noqa: E712
        )

        total = await self.db.scalar(
            select(func.count()).select_from(base_stmt.subquery())
        ) or 0

        ok_count = await self.db.scalar(
            select(func.count()).select_from(
                base_stmt.where(ImageRecordNew.label == "OK").subquery()
            )
        ) or 0

        ng_count = await self.db.scalar(
            select(func.count()).select_from(
                base_stmt.where(ImageRecordNew.label == "NG").subquery()
            )
        ) or 0

        na_count = await self.db.scalar(
            select(func.count()).select_from(
                base_stmt.where(ImageRecordNew.label == "NA").subquery()
            )
        ) or 0

        return {
            "model_id": model_id,
            "total": total,
            "ok_count": ok_count,
            "ng_count": ng_count,
            "na_count": na_count,
        }

    async def delete_image(self, image_id: int) -> bool:
        """删除图片记录"""
        stmt = delete(ImageRecordNew).where(ImageRecordNew.id == image_id)
        result = await self.db.execute(stmt)
        await self.db.commit()
        return result.rowcount > 0

    async def update_image_label(self, image_id: int, label: str) -> bool:
        """更新图片标签"""
        record = await self.get_image_by_id(image_id)
        if not record:
            return False

        record.label = label
        await self.db.commit()
        return True

    async def soft_delete_image(self, image_id: int) -> bool:
        """逻辑删除图片（训练时跳过，不删除原文件）"""
        record = await self.get_image_by_id(image_id)
        if not record:
            return False
        record.is_deleted = True
        await self.db.commit()
        return True

    async def batch_soft_delete(self, image_ids: List[int]) -> int:
        """批量逻辑删除，返回成功数量"""
        from sqlalchemy import update as sa_update
        stmt = (
            sa_update(ImageRecordNew)
            .where(ImageRecordNew.id.in_(image_ids))
            .values(is_deleted=True)
        )
        result = await self.db.execute(stmt)
        await self.db.commit()
        return result.rowcount

    async def restore_image(self, image_id: int) -> bool:
        """恢复逻辑删除的图片"""
        record = await self.get_image_by_id(image_id)
        if not record:
            return False
        record.is_deleted = False
        await self.db.commit()
        return True

    async def get_training_images(
        self,
        model_id: int,
        batch_ids: List[str],
    ) -> List[ImageRecordNew]:
        """获取训练用图片（仅 OK/NG 标签，排除已删除）"""
        stmt = select(ImageRecordNew).where(
            ImageRecordNew.model_id == model_id,
            ImageRecordNew.batch_id.in_(batch_ids),
            ImageRecordNew.label.in_(["OK", "NG"]),
            ImageRecordNew.is_deleted == False,  # noqa: E712
        )
        result = await self.db.execute(stmt)
        return list(result.scalars().all())

    async def classify_dataset(self, model_id: int, mode: str = "yolo") -> dict:
        """对数据集图片进行聚类分类

        YOLO 模式: YOLO backbone 特征 + DBSCAN 聚类 + 距离标注
        Prototype 模式: 特征提取 + 原型相似度匹配
        """
        # 1. 获取所有未删除的图片
        stmt = select(ImageRecordNew).where(
            ImageRecordNew.model_id == model_id,
            ImageRecordNew.is_deleted == False,  # noqa: E712
        )
        result = await self.db.execute(stmt)
        records = list(result.scalars().all())

        if not records:
            raise ValueError("该模型下没有图片数据")

        image_paths = [r.file_path for r in records]
        n = len(records)
        logger.info(f"[分类] 开始分类: model_id={model_id}, mode={mode}, count={n}")

        # 2. 提取特征
        features, valid_indices = await asyncio.to_thread(
            self._extract_features_batch, image_paths
        )

        if len(valid_indices) < 3:
            raise ValueError("有效图片不足 3 张，无法聚类")

        valid_records = [records[i] for i in valid_indices]
        n_valid = len(valid_records)
        logger.info(f"[分类] 特征提取完成: {n_valid}/{n} 张有效, 维度={features.shape[1]}")

        # 3. 根据模式分类
        if mode == "prototype":
            predictions, confidences = await self._classify_by_prototype(model_id, features)
        else:
            predictions, confidences = await asyncio.to_thread(
                self._classify_by_clustering, features
            )

        # 4. 构建结果
        results = []
        for i in range(n_valid):
            actual = valid_records[i].label
            pred = predictions[i]
            results.append({
                "image_id": valid_records[i].id,
                "file_path": valid_records[i].file_path,
                "prediction": pred,
                "confidence": round(float(confidences[i]), 4),
                "actual": actual,
                "is_correct": pred == actual,
            })

        success = sum(1 for r in results if r["prediction"] in ("OK", "NG"))
        correct = sum(1 for r in results if r["is_correct"])

        return {
            "total": n_valid,
            "success": success,
            "correct": correct,
            "accuracy": round(correct / max(success, 1) * 100, 2),
            "mode": mode,
            "results": results,
        }

    def _extract_features_batch(self, image_paths: List[str]) -> tuple:
        """批量提取特征"""
        from app.core.feature_extractor import get_extractor
        from app.services.train_service import get_base_model_path

        model_path = get_base_model_path("yolov8n-cls")
        extractor = get_extractor(model_path)

        features = []
        valid_indices = []
        total = len(image_paths)

        for i, path in enumerate(image_paths):
            try:
                feat = extractor.extract(path)
                features.append(feat)
                valid_indices.append(i)
            except Exception as e:
                logger.warning(f"特征提取失败 [{path}]: {e}")

            if (i + 1) % 100 == 0:
                logger.info(f"[分类] 特征提取进度: {i + 1}/{total}")

        return np.array(features), valid_indices

    def _classify_by_clustering(self, features: "np.ndarray") -> tuple:
        """DBSCAN 聚类 + 距离标注 OK/NG（参考 auto_classify_service）"""
        from sklearn.cluster import DBSCAN

        n = len(features)

        # Step 1: DBSCAN 聚类
        clustering = DBSCAN(eps=0.25, min_samples=min(3, n), metric="cosine")
        labels = clustering.fit_predict(features)

        unique = sorted(set(labels) - {-1})
        noise_count = int((labels == -1).sum())

        # 噪声点归入最近簇
        if noise_count > 0 and unique:
            centroids = {}
            for cid in unique:
                mask = labels == cid
                c = features[mask].mean(axis=0)
                norm = np.linalg.norm(c)
                if norm > 0:
                    c = c / norm
                centroids[cid] = c

            centroid_matrix = np.array([centroids[c] for c in unique])
            noise_indices = np.where(labels == -1)[0]
            for idx in noise_indices:
                sims = features[idx] @ centroid_matrix.T
                best = unique[int(np.argmax(sims))]
                labels[idx] = best

        if not unique:
            labels = np.zeros(n, dtype=int)

        # 计算质心
        final_unique = sorted(set(labels))
        centroids = {}
        for cid in final_unique:
            mask = labels == cid
            c = features[mask].mean(axis=0)
            norm = np.linalg.norm(c)
            if norm > 0:
                c = c / norm
            centroids[cid] = c

        # Step 2: OK/NG 标注
        predictions = ["OK"] * n
        confidences = [0.5] * n

        for cat_id in sorted(set(labels)):
            cat_indices = np.where(labels == cat_id)[0]
            cat_features = features[cat_indices]
            n_cat = len(cat_indices)

            centroid = centroids[cat_id]
            dists = 1 - cat_features @ centroid

            # 距离越小 = 越接近质心 = 越自信
            for i, idx in enumerate(cat_indices):
                # confidence: 到质心的余弦相似度
                confidences[idx] = float(1 - dists[i])

            if n_cat < 5:
                continue

            # IQR 离群点检测
            q1 = float(np.percentile(dists, 25))
            q3 = float(np.percentile(dists, 75))
            iqr = q3 - q1
            outlier_threshold = q3 + 2.5 * iqr
            min_threshold = float(np.percentile(dists, 93))
            threshold = max(outlier_threshold, min_threshold)

            # 类内 DBSCAN 二次验证
            sub_clustering = DBSCAN(
                eps=0.3,
                min_samples=max(3, n_cat // 10),
                metric="cosine",
            )
            sub_labels = sub_clustering.fit_predict(cat_features)
            unique_subs = sorted(set(sub_labels) - {-1})

            if not unique_subs:
                for i, idx in enumerate(cat_indices):
                    if dists[i] > threshold:
                        predictions[idx] = "NG"
                continue

            sub_counts = {s: int((sub_labels == s).sum()) for s in unique_subs}
            for s in unique_subs:
                if sub_counts[s] / n_cat < 0.05:
                    for i in np.where(sub_labels == s)[0]:
                        if dists[i] > threshold:
                            predictions[cat_indices[i]] = "NG"

            noise_mask = sub_labels == -1
            for i in np.where(noise_mask)[0]:
                if dists[i] > threshold:
                    predictions[cat_indices[i]] = "NG"

        return predictions, confidences

    async def _classify_by_prototype(self, model_id: int, features: "np.ndarray") -> tuple:
        """基于原型相似度匹配分类"""
        # 加载原型
        stmt = select(ModelPrototype).where(ModelPrototype.model_id == model_id)
        result = await self.db.execute(stmt)
        prototypes = result.scalars().all()

        if not prototypes:
            raise ValueError("该模型没有训练原型，请先进行原型训练")

        ok_protos = []
        ng_protos = []
        for p in prototypes:
            feature = np.frombuffer(p.feature_vector, dtype=np.float32).copy()
            if p.prototype_type == "OK":
                ok_protos.append(feature)
            else:
                ng_protos.append(feature)

        if not ok_protos:
            raise ValueError("没有 OK 原型，无法分类")

        n = len(features)
        predictions = ["OK"] * n
        confidences = [0.5] * n

        ok_matrix = np.array(ok_protos)
        ng_matrix = np.array(ng_protos) if ng_protos else None

        for i in range(n):
            feat = features[i]

            # 与 OK 原型最大相似度
            ok_sims = feat @ ok_matrix.T
            ok_max = float(np.max(ok_sims))

            # 与 NG 原型最大相似度
            ng_max = 0.0
            if ng_matrix is not None and len(ng_matrix) > 0:
                ng_sims = feat @ ng_matrix.T
                ng_max = float(np.max(ng_sims))

            # 分类逻辑
            if ng_max > ok_max:
                predictions[i] = "NG"
                confidences[i] = ng_max
            else:
                predictions[i] = "OK"
                confidences[i] = ok_max

        return predictions, confidences

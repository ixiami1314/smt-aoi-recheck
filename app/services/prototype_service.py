import json
import numpy as np
from typing import Optional, List, Dict, Any, Tuple
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sklearn.cluster import DBSCAN

from app.models.db_models import ModelPrototype, ImageRecordNew, Model, ModelVersion
from app.core.feature_extractor import get_extractor
from app.utils.logger import logger


class PrototypeService:
    """原型特征训练服务"""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def train_prototypes(
        self,
        model_id: int,
        batch_ids: List[str],
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """训练原型特征

        Args:
            model_id: 模型ID
            batch_ids: 批次ID列表
            params: 聚类参数 (eps, min_samples, min_cluster_ratio, version_id)

        Returns:
            训练结果统计
        """
        logger.info("=" * 60)
        logger.info("[原型训练] 开始训练")
        logger.info("=" * 60)

        if params is None:
            params = {}

        eps = params.get("eps", 0.3)
        min_samples = params.get("min_samples", 3)
        min_cluster_ratio = params.get("min_cluster_ratio", 0.05)

        logger.info(f"[参数] eps={eps}, min_samples={min_samples}, min_cluster_ratio={min_cluster_ratio}")

        # 获取YOLO模型路径（使用激活版本的训练模型作为特征提取器）
        yolo_model_path = await self._get_yolo_model_path(model_id)
        if yolo_model_path:
            logger.info(f"[特征提取] 使用YOLO训练模型提取特征: {yolo_model_path}")
            self.extractor = get_extractor(yolo_model_path)
        else:
            logger.warning("[特征提取] 未找到激活的YOLO版本，尝试使用已有特征向量")
            self.extractor = None

        # 1. 获取OK和NG图片
        ok_images = await self._get_images_by_label(model_id, batch_ids, "OK")
        ng_images = await self._get_images_by_label(model_id, batch_ids, "NG")

        logger.info(f"[数据] OK样本: {len(ok_images)}, NG样本: {len(ng_images)}")

        if not ok_images:
            raise ValueError("没有OK样本，无法训练原型")

        # 2. 清除旧原型
        await self._clear_old_prototypes(model_id)

        # 3. 处理OK样本 - 聚类并提取原型
        logger.info("-" * 40)
        logger.info("[OK样本] 开始处理...")
        ok_prototypes = await self._cluster_and_extract(
            ok_images, "OK", eps, min_samples, min_cluster_ratio
        )

        # 4. 处理NG样本 - 聚类并提取原型
        ng_prototypes = []
        if ng_images:
            logger.info("-" * 40)
            logger.info("[NG样本] 开始处理...")
            ng_prototypes = await self._cluster_and_extract(
                ng_images, "NG", eps, min_samples, min_cluster_ratio
            )

        # 5. 计算OK和NG原型之间的相似度
        if ok_prototypes and ng_prototypes:
            logger.info("-" * 40)
            logger.info("[跨类型相似度分析]")
            for i, ok_proto in enumerate(ok_prototypes):
                for j, ng_proto in enumerate(ng_prototypes):
                    sim = self._cosine_similarity(ok_proto["feature"], ng_proto["feature"])
                    logger.info(f"  OK聚类{i} vs NG聚类{j}: 相似度={sim:.4f}")

        # 6. 保存到数据库
        all_prototypes = ok_prototypes + ng_prototypes
        for proto in all_prototypes:
            await self._save_prototype(model_id, proto, batch_ids)

        await self.db.commit()

        result = {
            "model_id": model_id,
            "ok_clusters": len(ok_prototypes),
            "ng_clusters": len(ng_prototypes),
            "ok_samples": len(ok_images),
            "ng_samples": len(ng_images),
            "params": {"eps": eps, "min_samples": min_samples},
        }

        logger.info("=" * 60)
        logger.info(f"[原型训练] 完成! 结果: {result}")
        logger.info("=" * 60)
        return result

    async def _get_yolo_model_path(self, model_id: int) -> Optional[str]:
        """获取模型激活版本的YOLO模型文件路径"""
        # 获取模型
        stmt = select(Model).where(Model.id == model_id)
        result = await self.db.execute(stmt)
        model = result.scalar_one_or_none()
        if not model or not model.active_version_id:
            return None

        # 获取激活版本
        stmt = select(ModelVersion).where(ModelVersion.id == model.active_version_id)
        result = await self.db.execute(stmt)
        version = result.scalar_one_or_none()
        if not version or not version.file_path:
            return None

        return version.file_path

    async def _get_images_by_label(
        self,
        model_id: int,
        batch_ids: List[str],
        label: str,
    ) -> List[ImageRecordNew]:
        """获取指定标签的图片"""
        stmt = select(ImageRecordNew).where(
            ImageRecordNew.model_id == model_id,
            ImageRecordNew.batch_id.in_(batch_ids),
            ImageRecordNew.label == label,
        )
        result = await self.db.execute(stmt)
        return list(result.scalars().all())

    async def _cluster_and_extract(
        self,
        images: List[ImageRecordNew],
        label: str,
        eps: float,
        min_samples: int,
        min_cluster_ratio: float,
    ) -> List[Dict[str, Any]]:
        """聚类并提取原型特征"""
        if not images:
            return []

        # 提取所有图片的特征
        logger.info(f"  [{label}] 提取特征中...")
        features = []
        valid_images = []
        failed_count = 0

        for i, img in enumerate(images):
            try:
                if img.feature_vector:
                    # 使用已有特征
                    feat = np.array(json.loads(img.feature_vector))
                elif self.extractor:
                    # 使用YOLO模型提取新特征
                    feat = self.extractor.extract(img.file_path)
                    # 保存特征到图片记录
                    img.feature_vector = json.dumps(feat.tolist())
                else:
                    raise ValueError("无特征提取器，且图片无已有特征")
                features.append(feat)
                valid_images.append(img)

                # 每50张打印进度
                if (i + 1) % 50 == 0:
                    logger.info(f"    已处理: {i + 1}/{len(images)}")

            except Exception as e:
                failed_count += 1
                logger.warning(f"    特征提取失败 [{img.file_path}]: {e}")

        logger.info(f"  [{label}] 特征提取完成: 成功={len(features)}, 失败={failed_count}")

        if not features:
            logger.warning(f"  [{label}] 没有有效的特征")
            return []

        features = np.array(features)
        n_samples = len(features)

        # 分析特征分布
        logger.info(f"  [{label}] 特征维度: {features.shape}")
        logger.info(f"  [{label}] 特征均值范围: [{features.mean(axis=0).min():.4f}, {features.mean(axis=0).max():.4f}]")
        logger.info(f"  [{label}] 特征标准差范围: [{features.std(axis=0).min():.4f}, {features.std(axis=0).max():.4f}]")

        # 计算样本间相似度分布
        similarities = []
        for i in range(min(n_samples, 100)):  # 最多采样100个
            for j in range(i + 1, min(n_samples, 100)):
                sim = self._cosine_similarity(features[i], features[j])
                similarities.append(sim)

        if similarities:
            similarities = np.array(similarities)
            logger.info(f"  [{label}] 样本间相似度统计:")
            logger.info(f"    - 平均: {similarities.mean():.4f}")
            logger.info(f"    - 最小: {similarities.min():.4f}")
            logger.info(f"    - 最大: {similarities.max():.4f}")
            logger.info(f"    - 标准差: {similarities.std():.4f}")

        # 聚类
        logger.info(f"  [{label}] 执行DBSCAN聚类 (eps={eps}, min_samples={min_samples})...")
        clustering = DBSCAN(
            eps=eps,
            min_samples=min(min_samples, n_samples),
            metric='cosine'
        )
        labels = clustering.fit_predict(features)

        # 分析聚类结果
        unique_labels = set(labels) - {-1}  # 排除噪声
        noise_count = np.sum(labels == -1)

        logger.info(f"  [{label}] 聚类结果:")
        logger.info(f"    - 发现聚类数: {len(unique_labels)}")
        logger.info(f"    - 噪声点数量: {noise_count}/{n_samples} ({100*noise_count/n_samples:.1f}%)")

        # 打印每个聚类的详情
        for cluster_id in sorted(unique_labels):
            cluster_mask = labels == cluster_id
            cluster_count = np.sum(cluster_mask)
            logger.info(f"    - 聚类 {cluster_id}: {cluster_count} 个样本 ({100*cluster_count/n_samples:.1f}%)")

        prototypes = []

        for cluster_id in unique_labels:
            cluster_mask = labels == cluster_id
            cluster_features = features[cluster_mask]
            cluster_images = [img for img, m in zip(valid_images, cluster_mask) if m]
            cluster_count = len(cluster_images)

            # 检查是否为小聚类（可能是异常）
            if cluster_count / n_samples < min_cluster_ratio:
                logger.info(f"  [{label}] 聚类 {cluster_id} 太小 ({cluster_count}/{n_samples} < {min_cluster_ratio})，跳过")
                continue

            # 原型 = 聚类中心的特征（先计算，后续紧密度分析要用）
            prototype_feature = np.mean(cluster_features, axis=0)
            # L2归一化
            norm = np.linalg.norm(prototype_feature)
            if norm > 0:
                prototype_feature = prototype_feature / norm

            # 计算聚类内的平均相似度和紧密度
            compactness = 0.0
            spread = 0.0
            avg_intra_sim = 0.0

            if len(cluster_features) > 1:
                # 使用矩阵运算加速
                pairwise_sim = cluster_features @ cluster_features.T
                np.fill_diagonal(pairwise_sim, np.nan)
                avg_intra_sim = float(np.nanmean(pairwise_sim))
                compactness = round(float(np.nanmean(1 - pairwise_sim)), 4)

                # spread: 到质心距离的标准差
                dists_to_centroid = 1 - cluster_features @ prototype_feature
                spread = round(float(np.std(dists_to_centroid)), 4)
            elif len(cluster_features) == 1:
                avg_intra_sim = 1.0
                compactness = 0.0
                spread = 0.0

            logger.info(f"  [{label}] 聚类 {cluster_id}: 样本数={cluster_count}, "
                       f"avg_intra_sim={avg_intra_sim:.4f}, compactness={compactness:.4f}, spread={spread:.4f}")

            # 找最接近中心的图片作为代表
            distances = [
                1 - self._cosine_similarity(f, prototype_feature)
                for f in cluster_features
            ]
            rep_idx = np.argmin(distances)
            rep_distance = distances[rep_idx]

            logger.info(f"  [{label}] 生成原型: 聚类{cluster_id}, 样本数={cluster_count}, 中心距离={rep_distance:.4f}")

            prototypes.append({
                "type": label,
                "cluster_id": int(cluster_id),
                "feature": prototype_feature,
                "sample_count": cluster_count,
                "representative_image_id": cluster_images[rep_idx].id,
                "avg_intra_similarity": round(avg_intra_sim, 4),
                "compactness": compactness,
                "spread": spread,
            })

        return prototypes

    async def _save_prototype(
        self,
        model_id: int,
        proto: Dict[str, Any],
        batch_ids: List[str],
    ):
        """保存原型到数据库"""
        prototype = ModelPrototype(
            model_id=model_id,
            prototype_type=proto["type"],
            cluster_id=proto["cluster_id"],
            feature_vector=proto["feature"].astype(np.float32).tobytes(),
            sample_count=proto["sample_count"],
            representative_image_id=proto.get("representative_image_id"),
            source_batches=json.dumps(batch_ids),
            metrics=json.dumps({
                "compactness": proto.get("compactness", 0.0),
                "avg_intra_similarity": proto.get("avg_intra_similarity", 0.0),
                "spread": proto.get("spread", 0.0),
            }),
        )
        self.db.add(prototype)

    async def _clear_old_prototypes(self, model_id: int):
        """清除旧的原型"""
        stmt = select(ModelPrototype).where(ModelPrototype.model_id == model_id)
        result = await self.db.execute(stmt)
        old_prototypes = result.scalars().all()

        for p in old_prototypes:
            await self.db.delete(p)

        logger.info(f"清除旧原型: model_id={model_id}, count={len(old_prototypes)}")

    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """计算余弦相似度"""
        dot = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(dot / (norm1 * norm2))

    async def get_prototypes(self, model_id: int) -> Dict[str, Any]:
        """获取模型的所有原型"""
        stmt = select(ModelPrototype).where(ModelPrototype.model_id == model_id)
        result = await self.db.execute(stmt)
        prototypes = result.scalars().all()

        ok_protos = []
        ng_protos = []

        for p in prototypes:
            proto_metrics = {}
            if p.metrics:
                try:
                    proto_metrics = json.loads(p.metrics)
                except (json.JSONDecodeError, TypeError):
                    pass

            proto_info = {
                "id": p.id,
                "prototype_type": p.prototype_type,
                "cluster_id": p.cluster_id,
                "sample_count": p.sample_count,
                "representative_image_id": p.representative_image_id,
                "source_batches": json.loads(p.source_batches) if p.source_batches else [],
                "created_at": p.created_at.isoformat() if p.created_at else None,
                **proto_metrics,
            }

            if p.prototype_type == "OK":
                ok_protos.append(proto_info)
            else:
                ng_protos.append(proto_info)

        return {
            "model_id": model_id,
            "ok_prototypes": ok_protos,
            "ng_prototypes": ng_protos,
            "total_ok": len(ok_protos),
            "total_ng": len(ng_protos),
        }

    async def delete_prototype(self, prototype_id: int) -> bool:
        """删除单个原型"""
        stmt = select(ModelPrototype).where(ModelPrototype.id == prototype_id)
        result = await self.db.execute(stmt)
        prototype = result.scalar_one_or_none()

        if prototype:
            await self.db.delete(prototype)
            await self.db.commit()
            return True
        return False

    async def clear_prototypes(self, model_id: int) -> int:
        """清除模型的所有原型"""
        stmt = select(ModelPrototype).where(ModelPrototype.model_id == model_id)
        result = await self.db.execute(stmt)
        prototypes = result.scalars().all()

        count = len(prototypes)
        for p in prototypes:
            await self.db.delete(p)

        await self.db.commit()
        logger.info(f"清除原型: model_id={model_id}, count={count}")
        return count

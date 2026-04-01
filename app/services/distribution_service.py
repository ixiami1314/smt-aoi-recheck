import json
import asyncio
import numpy as np
from typing import Optional, List

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db_models import ModelVersion, TrainingTaskNew
from app.services.data_service import DataService
from app.core.feature_extractor import get_extractor
from app.utils.logger import logger


class DistributionService:
    """特征分布分析服务（多原型模式）

    对训练样本进行特征提取和分布分析，支持类内多簇。
    OK/NG 各自内部跑 DBSCAN 发现子簇，健康度和紧密度基于子簇计算。
    结果存储在 ModelVersion.metrics JSON 的 distribution 字段中。
    """

    MAX_TSNE_SAMPLES = 10000
    # DBSCAN 默认参数
    DBSCAN_EPS = 0.3
    DBSCAN_MIN_SAMPLES = 3

    def __init__(self, db: AsyncSession):
        self.db = db
        self.data_service = DataService(db)

    async def analyze_distribution(self, version_id: int) -> dict:
        """对指定版本进行特征分布分析

        Args:
            version_id: 模型版本 ID

        Returns:
            分布分析结果
        """
        # 1. 获取版本信息
        version = await self._get_version(version_id)
        if not version:
            raise ValueError(f"版本不存在: {version_id}")
        if not version.file_path:
            raise ValueError(f"版本 {version_id} 没有模型文件")

        # 2. 通过训练任务获取 batch_ids
        task = await self._get_task_by_version(version.model_id, version.version)
        if not task:
            raise ValueError(f"找不到版本 {version_id} 的训练任务")
        batch_ids = json.loads(task.batch_ids)

        # 3. 获取训练图片
        images = await self.data_service.get_training_images(version.model_id, batch_ids)
        if not images:
            raise ValueError("没有找到训练数据")

        ok_images = [img for img in images if img.label == "OK"]
        ng_images = [img for img in images if img.label == "NG"]
        logger.info(f"分布分析: 共 {len(images)} 张图片 (OK={len(ok_images)}, NG={len(ng_images)})")

        # 4. 提取特征（CPU 密集，放入线程池）
        features, labels = await asyncio.to_thread(
            self._extract_features, version.file_path, images
        )

        # 5. 计算指标和 t-SNE（CPU 密集，放入线程池）
        result = await asyncio.to_thread(
            self._compute_metrics, features, labels
        )

        # 6. 写入版本 metrics
        metrics = json.loads(version.metrics) if version.metrics else {}
        metrics["distribution"] = result
        version.metrics = json.dumps(metrics, ensure_ascii=False)
        await self.db.commit()

        logger.info(
            f"分布分析完成: version_id={version_id}, "
            f"health={result['health_score']}%, "
            f"silhouette={result['silhouette_score']}, "
            f"ok_clusters={result.get('ok_cluster_count', '?')}"
        )
        return result

    def _extract_features(
        self, model_path: str, images: list
    ) -> tuple[np.ndarray, list[str]]:
        """提取所有图片的特征向量"""
        extractor = get_extractor(model_path)
        features = []
        labels = []

        total = len(images)
        for i, img in enumerate(images):
            try:
                feat = extractor.extract(img.file_path)
                features.append(feat)
                labels.append(img.label)
            except Exception as e:
                logger.warning(f"提取特征失败 ({img.file_path}): {e}")
                continue

            if (i + 1) % 500 == 0:
                logger.info(f"特征提取进度: {i + 1}/{total}")

        return np.array(features), labels

    def _subcluster(
        self, features: np.ndarray, eps: float, min_samples: int
    ) -> tuple[np.ndarray, list[dict]]:
        """对一组特征跑 DBSCAN 聚类，返回子簇标签和质心信息

        Returns:
            (cluster_labels, centroids_info)
            cluster_labels: 每个样本的子簇ID (-1=噪声)
            centroids_info: [{"cluster_id": int, "centroid": ndarray, "sample_count": int}, ...]
        """
        from sklearn.cluster import DBSCAN

        if len(features) < 2:
            return np.zeros(len(features), dtype=int), []

        clustering = DBSCAN(
            eps=eps,
            min_samples=min(min_samples, len(features)),
            metric="cosine",
        )
        cluster_labels = clustering.fit_predict(features)

        unique_labels = set(cluster_labels) - {-1}
        centroids_info = []

        for cid in sorted(unique_labels):
            mask = cluster_labels == cid
            cluster_feats = features[mask]
            count = int(mask.sum())

            # 计算质心并 L2 归一化
            centroid = cluster_feats.mean(axis=0)
            norm = np.linalg.norm(centroid)
            if norm > 0:
                centroid = centroid / norm

            centroids_info.append({
                "cluster_id": int(cid),
                "centroid": centroid,
                "sample_count": count,
            })

        return cluster_labels, centroids_info

    def _compute_metrics(
        self, features: np.ndarray, labels: list[str]
    ) -> dict:
        """计算分布指标和 t-SNE 坐标（多原型模式）"""
        from sklearn.manifold import TSNE
        from sklearn.decomposition import PCA
        from sklearn.metrics import silhouette_score

        labels_arr = np.array(labels)
        ok_mask = labels_arr == "OK"
        ng_mask = labels_arr == "NG"
        ok_features = features[ok_mask]
        ng_features = features[ng_mask]

        total = len(features)
        ok_count = int(ok_mask.sum())
        ng_count = int(ng_mask.sum())

        # ========== 多原型: 对 OK 和 NG 分别聚类 ==========
        ok_cluster_labels = np.zeros(ok_count, dtype=int)
        ok_centroids = []
        ng_cluster_labels = np.zeros(max(ng_count, 1), dtype=int)
        ng_centroids = []

        if ok_count >= 2:
            ok_cluster_labels, ok_centroids = self._subcluster(
                ok_features, self.DBSCAN_EPS, self.DBSCAN_MIN_SAMPLES
            )
            # 如果聚类失败（所有噪声），退化为单簇
            if not ok_centroids:
                ok_centroids = [{
                    "cluster_id": 0,
                    "centroid": ok_features.mean(axis=0) / max(np.linalg.norm(ok_features.mean(axis=0)), 1e-8),
                    "sample_count": ok_count,
                }]
                ok_cluster_labels = np.zeros(ok_count, dtype=int)

        if ng_count >= 2:
            ng_cluster_labels, ng_centroids = self._subcluster(
                ng_features, self.DBSCAN_EPS, self.DBSCAN_MIN_SAMPLES
            )
            if not ng_centroids:
                ng_centroids = [{
                    "cluster_id": 0,
                    "centroid": ng_features.mean(axis=0) / max(np.linalg.norm(ng_features.mean(axis=0)), 1e-8),
                    "sample_count": ng_count,
                }]
                ng_cluster_labels = np.zeros(ng_count, dtype=int)

        # ========== Health Score (多原型) ==========
        # 每个样本 → 到最近的同类子簇质心的余弦距离 → 95 百分位阈值 → 全量落入率
        health_score = 0.0

        if ok_centroids:
            # OK 样本到最近 OK 子簇质心的距离
            ok_centroid_matrix = np.array([c["centroid"] for c in ok_centroids])
            # ok_features: (N_ok, D), ok_centroid_matrix: (K_ok, D)
            ok_sim_matrix = ok_features @ ok_centroid_matrix.T  # (N_ok, K_ok)
            ok_min_dists = 1 - ok_sim_matrix.max(axis=1)  # 到最近子簇的距离

            threshold_95 = float(np.percentile(ok_min_dists, 95))

            # 全量样本: 每个样本到最近的 OK 子簇质心的距离
            all_sim_matrix = features @ ok_centroid_matrix.T
            all_min_dists = 1 - all_sim_matrix.max(axis=1)
            within_count = int((all_min_dists <= threshold_95).sum())
            health_score = round(within_count / total * 100, 2)

        # ========== OK Compactness (子簇内加权平均) ==========
        ok_compactness = 0.0
        cluster_metrics = []

        for info in ok_centroids:
            cid = info["cluster_id"]
            mask = ok_cluster_labels == cid
            cluster_feats = ok_features[mask]
            count = info["sample_count"]

            if count > 1 and len(cluster_feats) > 1:
                # 子簇内平均余弦距离
                pairwise = 1 - cluster_feats @ cluster_feats.T
                np.fill_diagonal(pairwise, np.nan)
                compactness = float(np.nanmean(pairwise))
                avg_intra_sim = float(np.nanmean(1 - pairwise))
            else:
                compactness = 0.0
                avg_intra_sim = 1.0

            cluster_metrics.append({
                "type": "OK",
                "cluster_id": cid,
                "sample_count": count,
                "compactness": round(compactness, 4),
                "avg_intra_similarity": round(avg_intra_sim, 4),
            })

        # 加权平均紧密度
        total_ok_in_clusters = sum(m["sample_count"] for m in cluster_metrics)
        if total_ok_in_clusters > 0:
            ok_compactness = round(
                sum(m["compactness"] * m["sample_count"] for m in cluster_metrics) / total_ok_in_clusters,
                4,
            )

        # NG 子簇指标
        for info in ng_centroids:
            cid = info["cluster_id"]
            mask = ng_cluster_labels == cid
            cluster_feats = ng_features[mask]
            count = info["sample_count"]

            if count > 1 and len(cluster_feats) > 1:
                pairwise = 1 - cluster_feats @ cluster_feats.T
                np.fill_diagonal(pairwise, np.nan)
                compactness = float(np.nanmean(pairwise))
                avg_intra_sim = float(np.nanmean(1 - pairwise))
            else:
                compactness = 0.0
                avg_intra_sim = 1.0

            cluster_metrics.append({
                "type": "NG",
                "cluster_id": cid,
                "sample_count": count,
                "compactness": round(compactness, 4),
                "avg_intra_similarity": round(avg_intra_sim, 4),
            })

        # ========== Silhouette Score ==========
        sil_score = -1.0
        if ok_count >= 2 and ng_count >= 2:
            if total > 5000:
                sample_size = 5000
                ok_sample_idx = np.random.choice(ok_count, min(sample_size // 2, ok_count), replace=False)
                ng_sample_idx = np.random.choice(ng_count, min(sample_size // 2, ng_count), replace=False)
                sampled_features = np.vstack([ok_features[ok_sample_idx], ng_features[ng_sample_idx]])
                sampled_labels = np.array([0] * len(ok_sample_idx) + [1] * len(ng_sample_idx))
            else:
                sampled_features = features
                sampled_labels = ok_mask.astype(int)

            sil_score = round(
                float(silhouette_score(sampled_features, sampled_labels, metric="cosine")),
                4
            )

        # ========== t-SNE (按子簇着色) ==========
        tsne_x, tsne_y, tsne_labels_out, tsne_clusters = self._compute_tsne(
            features, labels_arr,
            ok_mask, ok_cluster_labels,
            ng_mask, ng_cluster_labels,
        )

        return {
            "health_score": health_score,
            "silhouette_score": sil_score,
            "ok_compactness": ok_compactness,
            "total_samples": total,
            "ok_count": ok_count,
            "ng_count": ng_count,
            "ok_cluster_count": len(ok_centroids),
            "ng_cluster_count": len(ng_centroids),
            "cluster_metrics": cluster_metrics,
            "tsne_x": tsne_x,
            "tsne_y": tsne_y,
            "tsne_labels": tsne_labels_out,
            "tsne_clusters": tsne_clusters,
        }

    def _compute_tsne(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        ok_mask: np.ndarray,
        ok_cluster_labels: np.ndarray,
        ng_mask: np.ndarray,
        ng_cluster_labels: np.ndarray,
    ) -> tuple[list, list, list, list]:
        """计算 t-SNE 降维坐标，同时返回子簇标签"""
        from sklearn.manifold import TSNE
        from sklearn.decomposition import PCA

        n = len(features)

        # 构建子簇标签数组（在全量特征上的索引）
        cluster_labels = np.array([""] * n, dtype=object)
        ok_indices = np.where(ok_mask)[0]
        ng_indices = np.where(ng_mask)[0]
        for i, idx in enumerate(ok_indices):
            cluster_labels[idx] = f"OK_{ok_cluster_labels[i]}"
        for i, idx in enumerate(ng_indices):
            cluster_labels[idx] = f"NG_{ng_cluster_labels[i]}"

        # 大样本采样
        if n > self.MAX_TSNE_SAMPLES:
            idx = np.random.choice(n, self.MAX_TSNE_SAMPLES, replace=False)
            sampled_features = features[idx]
            sampled_labels = labels[idx]
            sampled_clusters = cluster_labels[idx]
        else:
            sampled_features = features
            sampled_labels = labels
            sampled_clusters = cluster_labels

        # PCA 预降维
        pca_dim = min(50, sampled_features.shape[1])
        if sampled_features.shape[1] > pca_dim:
            pca = PCA(n_components=pca_dim, random_state=42)
            reduced = pca.fit_transform(sampled_features)
        else:
            reduced = sampled_features

        # t-SNE
        perplexity = min(30, max(5, (n - 1) // 3))
        tsne = TSNE(
            n_components=2,
            random_state=42,
            perplexity=perplexity,
            max_iter=1000,
        )
        coords = tsne.fit_transform(reduced)

        return (
            coords[:, 0].tolist(),
            coords[:, 1].tolist(),
            sampled_labels.tolist(),
            sampled_clusters.tolist(),
        )

    async def _get_version(self, version_id: int) -> Optional[ModelVersion]:
        stmt = select(ModelVersion).where(ModelVersion.id == version_id)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def _get_task_by_version(
        self, model_id: int, version: int
    ) -> Optional[TrainingTaskNew]:
        stmt = (
            select(TrainingTaskNew)
            .where(
                TrainingTaskNew.model_id == model_id,
                TrainingTaskNew.target_version == version,
            )
            .order_by(TrainingTaskNew.created_at.desc())
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

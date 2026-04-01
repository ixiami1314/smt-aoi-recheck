import uuid
import json
import asyncio
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict
from datetime import datetime

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, delete

from app.models.db_models import ClassifyTask
from app.services.data_service import DataService
from app.services.model_service import ModelService
from app.services.train_service import get_base_model_path
from app.core.feature_extractor import get_extractor
from app.utils.logger import logger

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# 内存缓存: task_id -> 分析结果
_tasks: Dict[str, dict] = {}


class AutoClassifyService:
    """AI 自动分类标注服务

    两步分类:
    1. 大类发现: DBSCAN 聚类发现视觉差异大的大类 (每个 = 一个潜在模型)
    2. OK/NG 标注: 大类内用距离异常 + 子簇分析标记少数为 NG
    """

    def __init__(self, db: AsyncSession):
        self.db = db
        self.data_service = DataService(db)
        self.model_service = ModelService(db)

    # ─── 持久化辅助 ───

    async def _save_task(self, directory: str, result: dict, recursive: bool = False):
        """保存/更新分析结果到数据库（按目录 upsert）"""
        import json as _json

        stmt = select(ClassifyTask).where(ClassifyTask.directory == directory)
        db_result = await self.db.execute(stmt)
        existing = db_result.scalar_one_or_none()

        result_copy = dict(result)
        # numpy 类型转 Python 原生
        result_json = _json.dumps(result_copy, default=_numpy_default)

        if existing:
            existing.task_id = result["task_id"]
            existing.recursive = recursive
            existing.total_images = result["total_images"]
            existing.total_categories = result["total_categories"]
            existing.duration_ms = result["duration_ms"]
            existing.status = "analyzed"
            existing.result_json = result_json
            existing.updated_at = datetime.now()
        else:
            record = ClassifyTask(
                directory=directory,
                task_id=result["task_id"],
                recursive=recursive,
                total_images=result["total_images"],
                total_categories=result["total_categories"],
                duration_ms=result["duration_ms"],
                status="analyzed",
                result_json=result_json,
            )
            self.db.add(record)

        await self.db.commit()

    async def _update_task_json(self, task_id: str, result: dict):
        """更新数据库中已有任务的 result_json"""
        import json as _json

        stmt = select(ClassifyTask).where(ClassifyTask.task_id == task_id)
        db_result = await self.db.execute(stmt)
        record = db_result.scalar_one_or_none()
        if record:
            record.result_json = _json.dumps(dict(result), default=_numpy_default)
            record.updated_at = datetime.now()
            await self.db.commit()

    async def _load_task_from_db(self, task_id: str) -> Optional[dict]:
        """从数据库加载任务"""
        stmt = select(ClassifyTask).where(ClassifyTask.task_id == task_id)
        db_result = await self.db.execute(stmt)
        record = db_result.scalar_one_or_none()
        if record:
            return json.loads(record.result_json)
        return None

    # ─── 核心分析 ───

    async def analyze_directory(
        self,
        directory: str,
        recursive: bool = False,
        params: Optional[dict] = None,
    ) -> dict:
        """分析目录中的图片, 自动分类 + 标注"""
        start_time = datetime.now()
        params = params or {}

        # 1. 扫描图片
        dir_path = Path(directory)
        if not dir_path.exists() or not dir_path.is_dir():
            raise ValueError(f"目录不存在或不是目录: {directory}")

        image_files = []
        pattern_iter = dir_path.rglob("*") if recursive else dir_path.iterdir()
        for f in sorted(pattern_iter):
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS:
                image_files.append(str(f))

        if not image_files:
            raise ValueError(f"目录中没有找到图片: {directory}")

        logger.info(f"[自动分类] 扫描到 {len(image_files)} 张图片")

        # 2. 提取特征
        features, valid_paths = await asyncio.to_thread(
            self._extract_features, image_files
        )

        if len(valid_paths) < 3:
            raise ValueError(f"有效图片不足 3 张, 无法聚类")

        n = len(valid_paths)
        logger.info(f"[自动分类] 特征提取完成: {n} 张, 维度={features.shape[1]}")

        # 3. 大类发现
        eps = params.get("eps", 0.25)
        min_samples = params.get("min_samples", 3)
        category_labels, category_centroids = self._discover_categories(
            features, eps, min_samples
        )

        unique_cats = sorted(set(category_labels))
        n_categories = len(unique_cats)
        logger.info(f"[自动分类] 发现 {n_categories} 个大类")

        # 4. OK/NG 标注
        okng_labels = self._classify_ok_ng(features, category_labels, category_centroids)

        # 5. 汇总统计
        categories = []
        for cat_id in unique_cats:
            mask = category_labels == cat_id
            cat_features = features[mask]
            cat_paths = [valid_paths[i] for i in range(n) if category_labels[i] == cat_id]
            cat_okng = [okng_labels[i] for i in range(n) if category_labels[i] == cat_id]
            ok_count = sum(1 for l in cat_okng if l == "OK")
            ng_count = sum(1 for l in cat_okng if l == "NG")

            # 代表性图片: 最接近质心的 5 张
            centroid = category_centroids[cat_id]
            dists = 1 - cat_features @ centroid
            rep_indices = np.argsort(dists)[:min(5, len(dists))]

            # 紧密度
            if len(cat_features) > 1:
                pairwise = cat_features @ cat_features.T
                np.fill_diagonal(pairwise, np.nan)
                compactness = float(np.nanmean(1 - pairwise))
                avg_sim = float(np.nanmean(pairwise))
            else:
                compactness = 0.0
                avg_sim = 1.0

            categories.append({
                "id": int(cat_id),
                "name": f"Category-{cat_id + 1}",
                "sample_count": int(mask.sum()),
                "ok_count": ok_count,
                "ng_count": ng_count,
                "representative_images": [cat_paths[i] for i in rep_indices],
                "compactness": round(compactness, 4),
                "avg_intra_similarity": round(avg_sim, 4),
            })

        # 6. t-SNE
        tsne_x, tsne_y = await asyncio.to_thread(
            self._compute_tsne, features
        )

        # 7. 构建图片列表
        images = []
        for i in range(n):
            p = Path(valid_paths[i])
            cat_id = int(category_labels[i])
            # 计算该图到所属大类质心的距离
            dist = float(1 - features[i] @ category_centroids[cat_id])
            # confidence: 距离越小越自信
            cat_mask = category_labels == cat_id
            max_dist = float(np.max(1 - features[cat_mask] @ category_centroids[cat_id]))
            confidence = round(1 - (dist / max(max_dist, 1e-8)), 4) if max_dist > 0 else 1.0

            images.append({
                "path": valid_paths[i],
                "filename": p.name,
                "category_id": cat_id,
                "label": okng_labels[i],
                "confidence": confidence,
                "distance_to_centroid": round(dist, 4),
            })

        duration = (datetime.now() - start_time).total_seconds() * 1000
        task_id = str(uuid.uuid4())[:8]

        result = {
            "task_id": task_id,
            "total_images": n,
            "total_categories": n_categories,
            "categories": categories,
            "images": images,
            "tsne_x": tsne_x,
            "tsne_y": tsne_y,
            "tsne_categories": [int(l) for l in category_labels],
            "tsne_labels": okng_labels,
            "duration_ms": round(duration, 1),
        }

        _tasks[task_id] = result

        # 持久化到数据库
        await self._save_task(directory, result, recursive)

        logger.info(
            f"[自动分类] 完成: task={task_id}, {n}张图片, {n_categories}个大类, "
            f"耗时{duration:.0f}ms"
        )
        return result

    def _extract_features(self, image_paths: List[str]) -> tuple:
        """提取所有图片的特征向量"""
        model_path = get_base_model_path("yolov8n-cls")
        extractor = get_extractor(model_path)

        features = []
        valid_paths = []
        total = len(image_paths)

        for i, path in enumerate(image_paths):
            try:
                feat = extractor.extract(path)
                features.append(feat)
                valid_paths.append(path)
            except Exception as e:
                logger.warning(f"特征提取失败 [{path}]: {e}")

            if (i + 1) % 100 == 0:
                logger.info(f"[自动分类] 特征提取进度: {i + 1}/{total}")

        return np.array(features), valid_paths

    def _discover_categories(
        self, features: np.ndarray, eps: float, min_samples: int
    ) -> tuple:
        """Step 1: DBSCAN 发现大类"""
        from sklearn.cluster import DBSCAN

        n = len(features)
        clustering = DBSCAN(
            eps=eps,
            min_samples=min(min_samples, n),
            metric="cosine",
        )
        labels = clustering.fit_predict(features)

        unique = sorted(set(labels) - {-1})
        noise_count = int((labels == -1).sum())

        # 噪声点归入最近簇
        if noise_count > 0 and unique:
            centroids = {}
            for cid in unique:
                mask = labels == cid
                centroids[cid] = features[mask].mean(axis=0)
                norm = np.linalg.norm(centroids[cid])
                if norm > 0:
                    centroids[cid] = centroids[cid] / norm

            centroid_matrix = np.array([centroids[c] for c in unique])
            noise_indices = np.where(labels == -1)[0]
            for idx in noise_indices:
                sims = features[idx] @ centroid_matrix.T
                best = unique[int(np.argmax(sims))]
                labels[idx] = best
            logger.info(f"  噪声点 {noise_count} 个已归入最近簇")

        # 如果没有簇, 全部作为一个簇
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

        # 如果簇太多 (>15), 合并小簇
        if len(final_unique) > 15:
            labels, centroids = self._merge_small_clusters(features, labels, centroids)

        return labels, centroids

    def _merge_small_clusters(
        self, features, labels, centroids, max_clusters=10
    ) -> tuple:
        """合并过多的小簇"""
        unique = sorted(set(labels))
        counts = {c: int((labels == c).sum()) for c in unique}

        while len(unique) > max_clusters:
            # 找最小簇
            smallest = min(unique, key=lambda c: counts[c])
            # 合并到最近的大簇
            best_sim = -1
            best_target = unique[0]
            for c in unique:
                if c == smallest:
                    continue
                sim = float(centroids[smallest] @ centroids[c])
                if sim > best_sim:
                    best_sim = sim
                    best_target = c

            labels[labels == smallest] = best_target
            # 重新计算目标簇质心
            mask = labels == best_target
            c = features[mask].mean(axis=0)
            norm = np.linalg.norm(c)
            if norm > 0:
                c = c / norm
            centroids[best_target] = c
            del centroids[smallest]

            unique = sorted(set(labels))
            counts = {c: int((labels == c).sum()) for c in unique}

        return labels, centroids

    def _classify_ok_ng(
        self,
        features: np.ndarray,
        category_labels: np.ndarray,
        centroids: Dict[int, np.ndarray],
    ) -> List[str]:
        """Step 2: 在每个大类内标记 OK/NG

        原则: OK 是绝对多数, NG 只标记极端偏离的少数 (目标 ~5-10%)
        策略:
        1. 计算每个样本到质心的余弦距离
        2. 用 IQR 方法识别极端离群点 (Q3 + 2.5*IQR)
        3. 类内 DBSCAN 做二次验证, 只把同时满足两个条件的标为 NG
        """
        from sklearn.cluster import DBSCAN

        n = len(features)
        result = ["OK"] * n

        for cat_id in sorted(set(category_labels)):
            cat_indices = np.where(category_labels == cat_id)[0]
            cat_features = features[cat_indices]
            n_cat = len(cat_indices)

            if n_cat < 5:
                # 太少, 全部标 OK
                continue

            # 1. 距离到质心
            centroid = centroids[cat_id]
            dists = 1 - cat_features @ centroid

            # 2. IQR 离群点检测: 只标记极端偏离的
            q1 = float(np.percentile(dists, 25))
            q3 = float(np.percentile(dists, 75))
            iqr = q3 - q1
            # 用宽松倍数: Q3 + 2.5*IQR, 确保只有极端离群点
            outlier_threshold = q3 + 2.5 * iqr
            # 同时设下限: 距离至少超过 Q95 才算异常
            min_threshold = float(np.percentile(dists, 93))
            threshold = max(outlier_threshold, min_threshold)

            # 3. 类内 DBSCAN (宽松参数, 减少噪声)
            clustering = DBSCAN(
                eps=0.3,
                min_samples=max(3, n_cat // 10),
                metric="cosine",
            )
            sub_labels = clustering.fit_predict(cat_features)

            unique_subs = sorted(set(sub_labels) - {-1})
            noise_mask = sub_labels == -1

            if not unique_subs:
                # 全噪声, 只按距离阈值标 NG
                for i, idx in enumerate(cat_indices):
                    if dists[i] > threshold:
                        result[idx] = "NG"
                continue

            # 4. 找多数子簇 (包含 >20% 样本的子簇为正常簇)
            sub_counts = {s: int((sub_labels == s).sum()) for s in unique_subs}

            for s in unique_subs:
                # 极少数子簇 (<5% 数量) + 距离超出阈值 = NG
                if sub_counts[s] / n_cat < 0.05:
                    for i in np.where(sub_labels == s)[0]:
                        if dists[i] > threshold:
                            result[cat_indices[i]] = "NG"

            # 5. 噪声点: 只标记距离超出阈值的
            for i in np.where(noise_mask)[0]:
                if dists[i] > threshold:
                    result[cat_indices[i]] = "NG"

        return result

    def _compute_tsne(self, features: np.ndarray) -> tuple:
        """计算 t-SNE 2D 坐标"""
        from sklearn.manifold import TSNE
        from sklearn.decomposition import PCA

        n = len(features)

        # PCA 预降维
        pca_dim = min(50, features.shape[1])
        if features.shape[1] > pca_dim:
            pca = PCA(n_components=pca_dim, random_state=42)
            reduced = pca.fit_transform(features)
        else:
            reduced = features

        perplexity = min(30, max(5, (n - 1) // 3))
        tsne = TSNE(
            n_components=2,
            random_state=42,
            perplexity=perplexity,
            max_iter=1000,
        )
        coords = tsne.fit_transform(reduced)

        return coords[:, 0].tolist(), coords[:, 1].tolist()

    # ─── 任务访问 ───

    def get_task(self, task_id: str) -> Optional[dict]:
        return _tasks.get(task_id)

    async def get_task_full(self, task_id: str) -> Optional[dict]:
        """获取任务，先查内存再查数据库"""
        task = _tasks.get(task_id)
        if task:
            return task
        return await self._load_task_from_db(task_id)

    async def get_task_by_directory(self, directory: str) -> Optional[dict]:
        """按目录路径查找历史记录"""
        stmt = select(ClassifyTask).where(ClassifyTask.directory == directory)
        db_result = await self.db.execute(stmt)
        record = db_result.scalar_one_or_none()
        if record:
            result = json.loads(record.result_json)
            # 同步到内存缓存
            _tasks[result["task_id"]] = result
            return result
        return None

    def get_task_images(
        self,
        task_id: str,
        category_id: Optional[int] = None,
        label: Optional[str] = None,
        skip: int = 0,
        limit: int = 100,
    ) -> dict:
        task = _tasks.get(task_id)
        if not task:
            raise ValueError(f"任务不存在: {task_id}")

        images = task["images"]
        if category_id is not None:
            images = [img for img in images if img["category_id"] == category_id]
        if label:
            images = [img for img in images if img["label"] == label]

        total = len(images)
        items = images[skip: skip + limit]

        return {"total": total, "items": items}

    async def relabel_images(self, task_id: str, updates: List[dict]) -> dict:
        """修改图片标签"""
        task = _tasks.get(task_id)
        if not task:
            # 尝试从数据库加载
            task = await self._load_task_from_db(task_id)
            if not task:
                raise ValueError(f"任务不存在: {task_id}")
            _tasks[task_id] = task

        update_map = {(u["path"], u.get("category_id")): u["label"] for u in updates}

        for img in task["images"]:
            key = (img["path"], img["category_id"])
            if key in update_map:
                img["label"] = update_map[key]

        # 重新统计
        self._recalc_category_stats(task)

        # 同步到数据库
        await self._update_task_json(task_id, task)

        return task

    def _recalc_category_stats(self, task: dict):
        """重新计算大类的 OK/NG 统计"""
        for cat in task["categories"]:
            cat_id = cat["id"]
            cat_images = [img for img in task["images"] if img["category_id"] == cat_id]
            cat["sample_count"] = len(cat_images)
            cat["ok_count"] = sum(1 for img in cat_images if img["label"] == "OK")
            cat["ng_count"] = sum(1 for img in cat_images if img["label"] == "NG")

        task["tsne_labels"] = [img["label"] for img in task["images"]]

    async def confirm_classification(
        self, task_id: str, categories: List[dict]
    ) -> dict:
        """确认分类: 创建模型 + 导入数据"""
        task = _tasks.get(task_id)
        if not task:
            task = await self._load_task_from_db(task_id)
            if not task:
                raise ValueError(f"任务不存在: {task_id}")
            _tasks[task_id] = task

        # 构建 category_id -> name 映射
        cat_map = {c["id"]: c for c in categories}

        created_models = []
        total_imported = 0

        for cat in task["categories"]:
            cat_id = cat["id"]
            user_cat = cat_map.get(cat_id)
            if not user_cat:
                continue

            name = user_cat.get("name", cat["name"])
            model_type = user_cat.get("type", "point")

            # 创建模型
            try:
                from app.models.schemas import ModelType
                model = await self.model_service.create_model(
                    name=name,
                    model_type=ModelType(model_type),
                )
            except ValueError as e:
                # 名称冲突, 加后缀
                name = f"{name}_{cat_id}"
                from app.models.schemas import ModelType
                model = await self.model_service.create_model(
                    name=name,
                    model_type=ModelType(model_type),
                )

            # 导入图片
            cat_images = [
                img for img in task["images"] if img["category_id"] == cat_id
            ]
            batch_id = f"auto-{datetime.now().strftime('%Y%m%d%H%M')}-{cat_id}"

            import_data = [
                {"path": img["path"], "label": img["label"]}
                for img in cat_images
            ]

            result = await self.data_service.import_images(
                model_id=model.id,
                batch_id=batch_id,
                images=import_data,
            )

            ok_count = sum(1 for img in cat_images if img["label"] == "OK")
            ng_count = sum(1 for img in cat_images if img["label"] == "NG")

            created_models.append({
                "model_id": model.id,
                "name": name,
                "imported": result["imported"],
                "ok": ok_count,
                "ng": ng_count,
            })
            total_imported += result["imported"]

        # 更新数据库状态为 confirmed
        stmt = select(ClassifyTask).where(ClassifyTask.task_id == task_id)
        db_result = await self.db.execute(stmt)
        record = db_result.scalar_one_or_none()
        if record:
            record.status = "confirmed"
            await self.db.commit()

        # 清理内存缓存
        _tasks.pop(task_id, None)

        return {
            "created_models": created_models,
            "total_imported": total_imported,
        }

    # ─── 历史记录管理 ───

    async def list_tasks(self) -> List[dict]:
        """列出所有历史记录（简要）"""
        stmt = select(ClassifyTask).order_by(ClassifyTask.updated_at.desc())
        db_result = await self.db.execute(stmt)
        records = db_result.scalars().all()

        return [
            {
                "task_id": r.task_id,
                "directory": r.directory,
                "recursive": r.recursive,
                "total_images": r.total_images,
                "total_categories": r.total_categories,
                "duration_ms": r.duration_ms,
                "status": r.status,
                "created_at": r.created_at.isoformat() if r.created_at else None,
                "updated_at": r.updated_at.isoformat() if r.updated_at else None,
            }
            for r in records
        ]

    async def delete_task(self, task_id: str) -> bool:
        """删除历史记录"""
        stmt = delete(ClassifyTask).where(ClassifyTask.task_id == task_id)
        await self.db.execute(stmt)
        await self.db.commit()
        _tasks.pop(task_id, None)
        return True


def _numpy_default(obj):
    """JSON 序列化 numpy 类型"""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

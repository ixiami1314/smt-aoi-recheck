import json
import numpy as np
from typing import Optional, List, Dict, Any, Tuple

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db_models import ModelPrototype, Model, ModelVersion
from app.core.feature_extractor import get_extractor
from app.utils.logger import logger


class PrototypeInferService:
    """基于原型特征的推理服务"""

    def __init__(self, db: AsyncSession):
        self.db = db

        # 原型缓存 {model_id: {"ok": [...], "ng": [...]}}
        self._cache: Dict[int, Dict[str, List[np.ndarray]]] = {}

    async def predict(
        self,
        model_id: int,
        image_path: str,
        ok_threshold: float = 0.85,
        ng_threshold: float = 0.80,
    ) -> Dict[str, Any]:
        """基于原型特征的推理

        Args:
            model_id: 模型ID
            image_path: 图片路径
            ok_threshold: OK匹配阈值
            ng_threshold: NG匹配阈值

        Returns:
            预测结果
        """
        # 1. 加载原型特征
        ok_protos, ng_protos = await self._load_prototypes(model_id)

        if not ok_protos:
            raise ValueError(f"模型 {model_id} 没有OK原型，请先训练原型")

        # 2. 获取YOLO模型路径并初始化特征提取器
        yolo_model_path = await self._get_yolo_model_path(model_id)
        extractor = get_extractor(yolo_model_path)

        # 3. 提取待测图特征
        test_feature = extractor.extract(image_path)

        # 3. 根据有无NG原型，采用不同策略
        if ng_protos:
            return self._predict_with_ng(
                test_feature, ok_protos, ng_protos,
                ok_threshold, ng_threshold
            )
        else:
            return self._predict_ok_only(
                test_feature, ok_protos, ok_threshold
            )

    def _predict_with_ng(
        self,
        test_feature: np.ndarray,
        ok_protos: List[Dict],
        ng_protos: List[Dict],
        ok_threshold: float,
        ng_threshold: float,
    ) -> Dict[str, Any]:
        """有NG原型时的推理逻辑

        流程:
        1. 先匹配NG原型
        2. 匹配上NG → 直接判NG
        3. 没匹配NG → 匹配OK原型
        4. 匹配上OK → 判OK
        5. 都没匹配 → 真NG
        """
        # 第一步：匹配NG原型
        ng_match = self._find_best_match(test_feature, ng_protos)

        if ng_match["similarity"] >= ng_threshold:
            # 匹配上NG → 直接判NG
            logger.info(f"匹配NG原型: similarity={ng_match['similarity']:.4f}")
            return {
                "prediction": "NG",
                "confidence": ng_match["similarity"],
                "matched_type": "NG",
                "matched_cluster": ng_match["cluster_idx"],
                "matched_cluster_id": ng_match["cluster_idx"],
                "cluster_size": ng_match.get("cluster_size"),
                "cluster_confidence": ng_match.get("cluster_confidence"),
                "reason": "matched_ng_prototype",
                "ok_similarity": None,
                "ng_similarity": ng_match["similarity"],
            }

        # 第二步：匹配OK原型
        ok_match = self._find_best_match(test_feature, ok_protos)

        if ok_match["similarity"] >= ok_threshold:
            # 匹配上OK → 判OK
            logger.info(f"匹配OK原型: similarity={ok_match['similarity']:.4f}")
            return {
                "prediction": "OK",
                "confidence": ok_match["similarity"],
                "matched_type": "OK",
                "matched_cluster": ok_match["cluster_idx"],
                "matched_cluster_id": ok_match["cluster_idx"],
                "cluster_size": ok_match.get("cluster_size"),
                "cluster_confidence": ok_match.get("cluster_confidence"),
                "reason": "matched_ok_prototype",
                "ok_similarity": ok_match["similarity"],
                "ng_similarity": ng_match["similarity"],
            }

        # 第三步：都没匹配上 → 真NG
        logger.info(f"无匹配: ok_sim={ok_match['similarity']:.4f}, ng_sim={ng_match['similarity']:.4f}")
        return {
            "prediction": "NG",
            "confidence": 1 - min(ok_match["similarity"], ng_match["similarity"]),
            "matched_type": None,
            "matched_cluster": None,
            "reason": "no_match_true_ng",
            "ok_similarity": ok_match["similarity"],
            "ng_similarity": ng_match["similarity"],
        }

    def _predict_ok_only(
        self,
        test_feature: np.ndarray,
        ok_protos: List[Dict],
        ok_threshold: float,
    ) -> Dict[str, Any]:
        """只有OK原型时的推理逻辑

        流程:
        1. 匹配OK原型
        2. 匹配上任意一个OK → 判OK
        3. 没匹配任何OK → 判NG
        """
        ok_match = self._find_best_match(test_feature, ok_protos)

        if ok_match["similarity"] >= ok_threshold:
            # 匹配上任意一个OK → 判OK
            logger.info(f"匹配OK原型: similarity={ok_match['similarity']:.4f}")
            return {
                "prediction": "OK",
                "confidence": ok_match["similarity"],
                "matched_type": "OK",
                "matched_cluster": ok_match["cluster_idx"],
                "matched_cluster_id": ok_match["cluster_idx"],
                "cluster_size": ok_match.get("cluster_size"),
                "cluster_confidence": ok_match.get("cluster_confidence"),
                "reason": "matched_ok_prototype",
                "ok_similarity": ok_match["similarity"],
                "ng_similarity": None,
            }

        # 没匹配上任何OK → 判NG
        logger.info(f"无OK匹配: similarity={ok_match['similarity']:.4f}")
        return {
            "prediction": "NG",
            "confidence": 1 - ok_match["similarity"],
            "matched_type": None,
            "matched_cluster": None,
            "matched_cluster_id": None,
            "cluster_size": None,
            "cluster_confidence": None,
            "reason": "no_ok_match",
            "ok_similarity": ok_match["similarity"],
            "ng_similarity": None,
        }

    def _find_best_match(
        self,
        feature: np.ndarray,
        prototypes: List[Dict],
    ) -> Dict[str, Any]:
        """找最佳匹配"""
        if not prototypes:
            return {"cluster_idx": -1, "similarity": 0.0}

        similarities = [
            self._cosine_similarity(feature, proto["feature"])
            for proto in prototypes
        ]
        best_idx = int(np.argmax(similarities))
        best_proto = prototypes[best_idx]

        # cluster_confidence: 样本在子簇中的典型程度
        # = similarity / avg_intra_similarity (归一化到合理范围)
        proto_metrics = best_proto.get("metrics", {})
        avg_intra_sim = proto_metrics.get("avg_intra_similarity", 0.0)
        cluster_confidence = None
        if avg_intra_sim > 0:
            cluster_confidence = round(min(float(similarities[best_idx]) / avg_intra_sim, 1.0), 4)

        return {
            "cluster_idx": best_idx,
            "similarity": float(similarities[best_idx]),
            "cluster_size": best_proto.get("sample_count"),
            "cluster_confidence": cluster_confidence,
        }

    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """计算余弦相似度"""
        # 特征向量已L2归一化，直接点积
        return float(np.dot(vec1, vec2))

    async def _load_prototypes(self, model_id: int) -> Tuple[List[Dict], List[Dict]]:
        """加载原型特征（带缓存），返回带元信息的原型列表"""
        # 检查缓存
        if model_id in self._cache:
            return self._cache[model_id]["ok"], self._cache[model_id]["ng"]

        # 从数据库加载
        stmt = select(ModelPrototype).where(ModelPrototype.model_id == model_id)
        result = await self.db.execute(stmt)
        prototypes = result.scalars().all()

        ok_protos = []
        ng_protos = []

        for p in prototypes:
            feature = np.frombuffer(p.feature_vector, dtype=np.float32).copy()
            proto_info = {
                "feature": feature,
                "cluster_id": p.cluster_id,
                "sample_count": p.sample_count,
            }
            # 加载metrics
            if p.metrics:
                try:
                    proto_info["metrics"] = json.loads(p.metrics)
                except (json.JSONDecodeError, TypeError):
                    proto_info["metrics"] = {}

            if p.prototype_type == "OK":
                ok_protos.append(proto_info)
            else:
                ng_protos.append(proto_info)

        # 缓存
        self._cache[model_id] = {"ok": ok_protos, "ng": ng_protos}
        logger.info(f"加载原型: model_id={model_id}, OK={len(ok_protos)}, NG={len(ng_protos)}")

        return ok_protos, ng_protos

    def clear_cache(self, model_id: Optional[int] = None):
        """清除缓存"""
        if model_id:
            self._cache.pop(model_id, None)
        else:
            self._cache.clear()

    async def get_status(self, model_id: int) -> Dict[str, Any]:
        """获取模型的原型推理状态"""
        ok_protos, ng_protos = await self._load_prototypes(model_id)

        return {
            "model_id": model_id,
            "mode": "prototype",
            "ok_prototype_count": len(ok_protos),
            "ng_prototype_count": len(ng_protos),
            "ready": len(ok_protos) > 0,
            "has_ng_prototypes": len(ng_protos) > 0,
        }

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


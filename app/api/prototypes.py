from typing import Optional, List
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import get_db
from app.services.prototype_service import PrototypeService
from app.utils.logger import logger

router = APIRouter(prefix="/api/prototypes", tags=["原型特征训练"])


# ==================== Request Models ====================

class TrainRequest(BaseModel):
    """训练原型请求"""
    model_id: int
    batch_ids: List[str]
    params: Optional[dict] = None  # {eps, min_samples, min_cluster_ratio}


class TrainParams(BaseModel):
    """训练参数"""
    eps: Optional[float] = 0.3
    min_samples: Optional[int] = 3
    min_cluster_ratio: Optional[float] = 0.05


# ==================== Dependencies ====================

def get_service(db: AsyncSession = Depends(get_db)) -> PrototypeService:
    return PrototypeService(db)


# ==================== API Endpoints ====================

@router.post("/train")
async def train_prototypes(
    request: TrainRequest,
    req: Request,
    service: PrototypeService = Depends(get_service),
):
    """训练原型特征

    对指定批次的图片进行聚类分析，生成OK/NG原型特征

    Args:
        model_id: 模型ID
        batch_ids: 批次ID列表
        params: 聚类参数
            - eps: DBSCAN聚类半径，默认0.3
            - min_samples: 最小聚类样本数，默认3
            - min_cluster_ratio: 最小聚类占比，默认0.05

    Returns:
        训练结果统计
    """
    client_ip = req.client.host if req.client else "unknown"
    logger.info(f"[API] 原型训练: model_id={request.model_id}, batches={request.batch_ids}, client={client_ip}")

    try:
        result = await service.train_prototypes(
            model_id=request.model_id,
            batch_ids=request.batch_ids,
            params=request.params,
        )
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("")
async def list_prototypes(
    model_id: int,
    service: PrototypeService = Depends(get_service),
):
    """获取模型的原型列表

    Args:
        model_id: 模型ID

    Returns:
        OK/NG原型列表及统计信息
    """
    try:
        result = await service.get_prototypes(model_id)
        return result
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.delete("/{prototype_id}")
async def delete_prototype(
    prototype_id: int,
    service: PrototypeService = Depends(get_service),
):
    """删除单个原型

    Args:
        prototype_id: 原型ID

    Returns:
        删除结果
    """
    success = await service.delete_prototype(prototype_id)
    if not success:
        raise HTTPException(status_code=404, detail="原型不存在")
    return {"deleted": True, "prototype_id": prototype_id}


@router.delete("")
async def clear_prototypes(
    model_id: int,
    service: PrototypeService = Depends(get_service),
):
    """清除模型的所有原型

    Args:
        model_id: 模型ID

    Returns:
        删除数量
    """
    count = await service.clear_prototypes(model_id)
    return {"deleted_count": count, "model_id": model_id}

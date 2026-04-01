from typing import List
import json
from fastapi import APIRouter, Depends, HTTPException, Request, Query
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import get_db
from app.services.version_service import VersionService
from app.services.distribution_service import DistributionService
from app.utils.logger import logger

router = APIRouter(prefix="/api/versions", tags=["版本管理"])


class VersionLoadRequest(BaseModel):
    version_id: int


def get_service(db: AsyncSession = Depends(get_db)) -> VersionService:
    return VersionService(db)


@router.post("/{version_id}/load")
async def load_version(
    version_id: int,
    req: Request,
    service: VersionService = Depends(get_service),
):
    """加载版本到GPU"""
    client_ip = req.client.host if req.client else "unknown"
    logger.info(f"[API] 加载版本: version_id={version_id}, client={client_ip}")

    try:
        success = await service.load_version(version_id)
        return {"message": "版本加载成功", "version_id": version_id}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/{version_id}/activate")
async def activate_version(
    version_id: int,
    req: Request,
    service: VersionService = Depends(get_service),
):
    """激活版本（设为推理用版本）- 原子操作"""
    client_ip = req.client.host if req.client else "unknown"
    logger.info(f"[API] 激活版本: version_id={version_id}, client={client_ip}")

    try:
        success = await service.activate_version(version_id)
        return {"message": "版本激活成功", "version_id": version_id}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/{version_id}/unload")
async def unload_version(
    version_id: int,
    req: Request,
    service: VersionService = Depends(get_service),
):
    """卸载版本释放显存"""
    client_ip = req.client.host if req.client else "unknown"
    logger.info(f"[API] 卸载版本: version_id={version_id}, client={client_ip}")

    success = await service.unload_version(version_id)
    return {"message": "版本已卸载", "version_id": version_id}


@router.get("")
async def list_versions(
    model_id: int = Query(..., description="模型ID"),
    service: VersionService = Depends(get_service),
):
    """列出模型所有版本"""
    versions = await service.list_versions(model_id)
    return [
        {
            "id": v.id,
            "model_id": v.model_id,
            "version": v.version,
            "status": v.status,
            "is_loaded": bool(v.is_loaded),
            "metrics": json.loads(v.metrics) if v.metrics else None,
            "trained_at": v.trained_at,
            "created_at": v.created_at,
        }
        for v in versions
    ]


@router.get("/{version_id}")
async def get_version(
    version_id: int,
    service: VersionService = Depends(get_service),
):
    """获取版本详情"""
    version = await service.get_by_id(version_id)
    if not version:
        raise HTTPException(status_code=404, detail="版本不存在")

    import json
    return {
        "id": version.id,
        "model_id": version.model_id,
        "version": version.version,
        "status": version.status,
        "file_path": version.file_path,
        "metrics": json.loads(version.metrics) if version.metrics else None,
        "is_loaded": bool(version.is_loaded),
        "trained_at": version.trained_at,
        "created_at": version.created_at,
    }


@router.get("/{version_id}/distribution")
async def get_distribution(
    version_id: int,
    service: VersionService = Depends(get_service),
):
    """获取版本的特征分布数据"""
    version = await service.get_by_id(version_id)
    if not version:
        raise HTTPException(status_code=404, detail="版本不存在")

    metrics = json.loads(version.metrics) if version.metrics else {}
    distribution = metrics.get("distribution")

    if not distribution:
        raise HTTPException(status_code=404, detail="分布数据尚未生成，请先执行分析")

    return distribution


@router.post("/{version_id}/distribution/analyze")
async def analyze_distribution(
    version_id: int,
    db: AsyncSession = Depends(get_db),
):
    """手动触发特征分布分析"""
    dist_service = DistributionService(db)
    try:
        result = await dist_service.analyze_distribution(version_id)
        return {"message": "分布分析完成", "data": result}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"分布分析失败: {e}")
        raise HTTPException(status_code=500, detail=f"分布分析失败: {str(e)}")


@router.delete("/{version_id}")
async def delete_version(
    version_id: int,
    req: Request,
    service: VersionService = Depends(get_service),
):
    """删除版本"""
    client_ip = req.client.host if req.client else "unknown"
    logger.info(f"[API] 删除版本: version_id={version_id}, client={client_ip}")

    try:
        success = await service.delete_version(version_id)
        if not success:
            raise HTTPException(status_code=404, detail="版本不存在")
        return {"message": "删除成功"}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

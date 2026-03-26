from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import get_db
from app.models.schemas import (
    GroupType, LabelType, DefectType,
    ScanRequest, ScanResponse, ImageListResponse, StatsResponse
)
from app.services.data_service import DataService
from app.config import settings

router = APIRouter(prefix="/api/data", tags=["数据管理"])


def get_data_service(db: AsyncSession = Depends(get_db)) -> DataService:
    return DataService(db, settings.data_dir)


@router.post("/scan", response_model=ScanResponse)
async def scan_directory(
    request: ScanRequest,
    service: DataService = Depends(get_data_service),
):
    """扫描目录，解析元数据入库"""
    try:
        return await service.scan_directory(request.group_type, request.directory)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/images", response_model=ImageListResponse)
async def list_images(
    group_type: Optional[GroupType] = None,
    group_id: Optional[str] = None,
    label: Optional[LabelType] = None,
    defect_type: Optional[DefectType] = None,
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    service: DataService = Depends(get_data_service),
):
    """查询图片列表"""
    return await service.get_images(
        group_type=group_type,
        group_id=group_id,
        label=label,
        defect_type=defect_type,
        skip=skip,
        limit=limit,
    )


@router.get("/stats/{group_type}/{group_id}", response_model=StatsResponse)
async def get_stats(
    group_type: GroupType,
    group_id: str,
    service: DataService = Depends(get_data_service),
):
    """获取统计数据"""
    return await service.get_stats(group_type, group_id)


@router.delete("/images/{image_id}")
async def delete_image(
    image_id: int,
    service: DataService = Depends(get_data_service),
):
    """删除图片记录"""
    success = await service.delete_image(image_id)
    if not success:
        raise HTTPException(status_code=404, detail="图片不存在")
    return {"message": "删除成功"}

import time
from pathlib import Path
from typing import Optional, List

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import get_db
from app.models.schemas import LabelTypeNew
from app.services.data_service_new import DataServiceNew
from app.utils.logger import logger, log_data_event

router = APIRouter(prefix="/api/v2/images", tags=["数据管理"])


class ImageImportItem(BaseModel):
    path: str
    label: LabelTypeNew


class ImageImportRequest(BaseModel):
    model_id: int
    batch_id: str
    images: List[ImageImportItem]


class ImageUpdateRequest(BaseModel):
    label: str


def get_service(db: AsyncSession = Depends(get_db)) -> DataServiceNew:
    return DataServiceNew(db)


@router.post("/import")
async def import_images(
    request: ImageImportRequest,
    req: Request,
    service: DataServiceNew = Depends(get_service),
):
    """批量导入图片"""
    start_time = time.time()
    client_ip = req.client.host if req.client else "unknown"

    logger.info(
        f"[API] 导入图片: model_id={request.model_id}, "
        f"batch={request.batch_id}, count={len(request.images)}, client={client_ip}"
    )

    try:
        result = await service.import_images(
            request.model_id,
            request.batch_id,
            [{"path": img.path, "label": img.label} for img in request.images],
        )
        duration = (time.time() - start_time) * 1000

        log_data_event(
            "导入完成",
            count=result["imported"],
            details={
                "batch_id": request.batch_id,
                "skipped": result["skipped"],
                "errors": len(result["errors"]),
                "duration_ms": round(duration, 2),
            }
        )

        result["duration_ms"] = round(duration, 2)
        return result
    except ValueError as e:
        logger.error(f"[API] 导入失败: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))


@router.get("")
async def list_images(
    model_id: Optional[int] = None,
    label: Optional[LabelTypeNew] = None,
    batch_id: Optional[str] = None,
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    service: DataServiceNew = Depends(get_service),
):
    """查询图片列表"""
    return await service.get_images(
        model_id=model_id,
        label=label,
        batch_id=batch_id,
        skip=skip,
        limit=limit,
    )


@router.get("/batches/{model_id}")
async def list_batches(
    model_id: int,
    service: DataServiceNew = Depends(get_service),
):
    """获取模型的所有批次"""
    batches = await service.get_batch_ids(model_id)
    return {"model_id": model_id, "batches": batches}


@router.get("/stats/{model_id}")
async def get_stats(
    model_id: int,
    service: DataServiceNew = Depends(get_service),
):
    """获取统计数据"""
    return await service.get_stats(model_id)


@router.get("/{image_id}")
async def get_image(
    image_id: int,
    service: DataServiceNew = Depends(get_service),
):
    """获取图片详情"""
    image = await service.get_image_by_id(image_id)
    if not image:
        raise HTTPException(status_code=404, detail="图片不存在")

    return {
        "id": image.id,
        "model_id": image.model_id,
        "file_path": image.file_path,
        "label": image.label,
        "batch_id": image.batch_id,
        "created_at": image.created_at,
    }


@router.patch("/{image_id}")
async def update_image_label(
    image_id: int,
    request: ImageUpdateRequest,
    req: Request,
    service: DataServiceNew = Depends(get_service),
):
    """更新图片标签"""
    client_ip = req.client.host if req.client else "unknown"
    logger.info(f"[API] 更新图片标签: image_id={image_id}, label={request.label}, client={client_ip}")

    success = await service.update_image_label(image_id, request.label)
    if not success:
        raise HTTPException(status_code=404, detail="图片不存在")

    return {"message": "更新成功"}


@router.delete("/{image_id}")
async def delete_image(
    image_id: int,
    req: Request,
    service: DataServiceNew = Depends(get_service),
):
    """删除图片记录"""
    client_ip = req.client.host if req.client else "unknown"
    logger.info(f"[API] 删除图片: image_id={image_id}, client={client_ip}")

    success = await service.delete_image(image_id)
    if not success:
        raise HTTPException(status_code=404, detail="图片不存在")

    log_data_event("删除图片", count=1, details={"image_id": image_id})
    return {"message": "删除成功"}

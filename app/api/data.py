import os
import time
from pathlib import Path
from typing import Optional, List

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import get_db
from app.models.schemas import LabelTypeNew
from app.services.data_service import DataService
from app.utils.logger import logger, log_data_event

router = APIRouter(prefix="/api/images", tags=["数据管理"])

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _detect_label(filename: str) -> str:
    """从文件名自动检测标签: xxx_OK.jpg -> OK, xxx_NG.jpg -> NG"""
    name = filename.upper()
    if "_OK." in name:
        return "OK"
    if "_NG." in name:
        return "NG"
    return "NA"


class ImageImportItem(BaseModel):
    path: str
    label: LabelTypeNew


class ImageImportRequest(BaseModel):
    model_id: int
    batch_id: str
    images: List[ImageImportItem]


class DirectoryImportRequest(BaseModel):
    model_id: int
    batch_id: str
    directory: str
    recursive: bool = False


class ImageUpdateRequest(BaseModel):
    label: str


class BatchSoftDeleteRequest(BaseModel):
    image_ids: List[int]


class ClassifyDatasetRequest(BaseModel):
    mode: str = "yolo"  # "yolo" or "prototype"


def get_service(db: AsyncSession = Depends(get_db)) -> DataService:
    return DataService(db)


@router.post("/import")
async def import_images(
    request: ImageImportRequest,
    req: Request,
    service: DataService = Depends(get_service),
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


@router.post("/import/directory")
async def import_from_directory(
    request: DirectoryImportRequest,
    req: Request,
    service: DataService = Depends(get_service),
):
    """从目录扫描并导入图片

    自动扫描目录中的图片文件，根据文件名中的 _OK/_NG 后缀自动识别标签。
    """
    client_ip = req.client.host if req.client else "unknown"
    dir_path = Path(request.directory)

    if not dir_path.exists():
        raise HTTPException(status_code=400, detail=f"目录不存在: {request.directory}")
    if not dir_path.is_dir():
        raise HTTPException(status_code=400, detail=f"路径不是目录: {request.directory}")

    # 扫描图片文件
    images = []
    if request.recursive:
        pattern_iter = dir_path.rglob("*")
    else:
        pattern_iter = dir_path.iterdir()

    for f in sorted(pattern_iter):
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS:
            label = _detect_label(f.name)
            images.append({"path": str(f), "label": label})

    if not images:
        raise HTTPException(status_code=400, detail=f"目录中没有找到图片文件: {request.directory}")

    logger.info(
        f"[API] 目录导入: model_id={request.model_id}, batch={request.batch_id}, "
        f"dir={request.directory}, found={len(images)}, client={client_ip}"
    )

    start_time = time.time()
    try:
        result = await service.import_images(
            request.model_id,
            request.batch_id,
            images,
        )
        duration = (time.time() - start_time) * 1000
        result["scanned"] = len(images)
        result["duration_ms"] = round(duration, 2)
        log_data_event(
            "目录导入完成",
            count=result["imported"],
            details={
                "batch_id": request.batch_id,
                "directory": request.directory,
                "scanned": len(images),
                "skipped": result["skipped"],
                "duration_ms": round(duration, 2),
            }
        )
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("")
async def list_images(
    model_id: Optional[int] = None,
    label: Optional[LabelTypeNew] = None,
    batch_id: Optional[str] = None,
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    service: DataService = Depends(get_service),
):
    """查询图片列表"""
    return await service.get_images(
        model_id=model_id,
        label=label,
        batch_id=batch_id,
        skip=skip,
        limit=limit,
    )


@router.post("/batch/soft-delete")
async def batch_soft_delete(
    request: BatchSoftDeleteRequest,
    req: Request,
    service: DataService = Depends(get_service),
):
    """批量逻辑删除图片"""
    if not request.image_ids:
        raise HTTPException(status_code=400, detail="image_ids 不能为空")

    client_ip = req.client.host if req.client else "unknown"
    logger.info(f"[API] 批量逻辑删除: count={len(request.image_ids)}, client={client_ip}")

    count = await service.batch_soft_delete(request.image_ids)
    log_data_event("批量逻辑删除", count=count)
    return {"message": f"已从数据集中移除 {count} 张图片", "count": count}


@router.post("/classify/{model_id}")
async def classify_dataset(
    model_id: int,
    request: ClassifyDatasetRequest,
    req: Request,
    service: DataService = Depends(get_service),
):
    """对数据集图片进行聚类分类

    YOLO 模式: 提取 YOLO backbone 特征 → DBSCAN 聚类 → 距离异常检测标注 OK/NG
    Prototype 模式: 提取特征 → 与已训练原型匹配 → 基于相似度标注 OK/NG
    """
    client_ip = req.client.host if req.client else "unknown"
    start_time = time.time()
    logger.info(f"[API] 数据集聚类分类: model_id={model_id}, mode={request.mode}, client={client_ip}")

    try:
        result = await service.classify_dataset(model_id, request.mode)
        duration = (time.time() - start_time) * 1000
        result["duration_ms"] = round(duration, 2)
        logger.info(f"[API] 聚类分类完成: model_id={model_id}, success={result['success']}/{result['total']}, duration={duration:.0f}ms")
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/batches/{model_id}")
async def list_batches(
    model_id: int,
    service: DataService = Depends(get_service),
):
    """获取模型的所有批次"""
    batches = await service.get_batch_ids(model_id)
    return {"model_id": model_id, "batches": batches}


@router.get("/stats/{model_id}")
async def get_stats(
    model_id: int,
    service: DataService = Depends(get_service),
):
    """获取统计数据"""
    return await service.get_stats(model_id)


# 图片缩略图/预览 —— 必须放在 /{image_id} 之前，否则会被当作 image_id 解析
@router.get("/{image_id}/file")
async def get_image_file(
    image_id: int,
    service: DataService = Depends(get_service),
):
    """获取图片文件（用于前端展示缩略图/预览）"""
    image = await service.get_image_by_id(image_id)
    if not image:
        raise HTTPException(status_code=404, detail="图片不存在")

    file_path = Path(image.file_path)
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="图片文件不存在")

    # 根据扩展名确定 media type
    suffix = file_path.suffix.lower()
    media_types = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".bmp": "image/bmp",
        ".tif": "image/tiff",
        ".tiff": "image/tiff",
    }
    media_type = media_types.get(suffix, "application/octet-stream")

    return FileResponse(str(file_path), media_type=media_type)


@router.get("/{image_id}")
async def get_image(
    image_id: int,
    service: DataService = Depends(get_service),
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
    service: DataService = Depends(get_service),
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
    service: DataService = Depends(get_service),
):
    """删除图片记录"""
    client_ip = req.client.host if req.client else "unknown"
    logger.info(f"[API] 删除图片: image_id={image_id}, client={client_ip}")

    success = await service.delete_image(image_id)
    if not success:
        raise HTTPException(status_code=404, detail="图片不存在")

    log_data_event("删除图片", count=1, details={"image_id": image_id})
    return {"message": "删除成功"}


@router.patch("/{image_id}/soft-delete")
async def soft_delete_image(
    image_id: int,
    req: Request,
    service: DataService = Depends(get_service),
):
    """逻辑删除图片（训练时跳过，不删除原文件）"""
    client_ip = req.client.host if req.client else "unknown"
    logger.info(f"[API] 逻辑删除图片: image_id={image_id}, client={client_ip}")

    success = await service.soft_delete_image(image_id)
    if not success:
        raise HTTPException(status_code=404, detail="图片不存在")

    return {"message": "已从数据集中移除"}


@router.patch("/{image_id}/restore")
async def restore_image(
    image_id: int,
    req: Request,
    service: DataService = Depends(get_service),
):
    """恢复逻辑删除的图片"""
    client_ip = req.client.host if req.client else "unknown"
    logger.info(f"[API] 恢复图片: image_id={image_id}, client={client_ip}")

    success = await service.restore_image(image_id)
    if not success:
        raise HTTPException(status_code=404, detail="图片不存在")

    return {"message": "已恢复到数据集"}

from typing import Optional, List

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import get_db
from app.services.auto_classify_service import AutoClassifyService
from app.utils.logger import logger

router = APIRouter(prefix="/api/auto-classify", tags=["AI自动分类"])


class AnalyzeRequest(BaseModel):
    directory: str
    recursive: bool = False
    params: Optional[dict] = None


class RelabelItem(BaseModel):
    path: str
    category_id: int
    label: str  # "OK" or "NG"


class RelabelRequest(BaseModel):
    task_id: str
    images: List[RelabelItem]


class CategoryConfirm(BaseModel):
    id: int
    name: str
    type: str = "point"  # "point" or "part"


class ConfirmRequest(BaseModel):
    task_id: str
    categories: List[CategoryConfirm]


class RefreshRequest(BaseModel):
    directory: str
    recursive: bool = False
    params: Optional[dict] = None


def get_service(db: AsyncSession = Depends(get_db)) -> AutoClassifyService:
    return AutoClassifyService(db)


@router.post("/analyze")
async def analyze_directory(
    request: AnalyzeRequest,
    req: Request,
    service: AutoClassifyService = Depends(get_service),
):
    """分析目录中的图片，自动发现大类并标注OK/NG"""
    client_ip = req.client.host if req.client else "unknown"
    logger.info(
        f"[API] 自动分类分析: directory={request.directory}, "
        f"recursive={request.recursive}, client={client_ip}"
    )

    try:
        result = await service.analyze_directory(
            directory=request.directory,
            recursive=request.recursive,
            params=request.params,
        )
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"[API] 自动分类分析失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"分析失败: {str(e)}")


@router.post("/refresh")
async def refresh_analysis(
    request: RefreshRequest,
    req: Request,
    service: AutoClassifyService = Depends(get_service),
):
    """重新分析指定目录（覆盖历史记录）"""
    client_ip = req.client.host if req.client else "unknown"
    logger.info(
        f"[API] 刷新分析: directory={request.directory}, client={client_ip}"
    )

    try:
        result = await service.analyze_directory(
            directory=request.directory,
            recursive=request.recursive,
            params=request.params,
        )
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"[API] 刷新分析失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"分析失败: {str(e)}")


@router.get("/task/{task_id}/images")
async def get_task_images(
    task_id: str,
    category_id: Optional[int] = None,
    label: Optional[str] = None,
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500),
    service: AutoClassifyService = Depends(get_service),
):
    """获取任务的图片列表（分页）"""
    try:
        return service.get_task_images(
            task_id=task_id,
            category_id=category_id,
            label=label,
            skip=skip,
            limit=limit,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/relabel")
async def relabel_images(
    request: RelabelRequest,
    service: AutoClassifyService = Depends(get_service),
):
    """修改图片的 OK/NG 标签"""
    try:
        result = await service.relabel_images(
            task_id=request.task_id,
            images=[{"path": img.path, "category_id": img.category_id, "label": img.label} for img in request.images],
        )
        # 只返回更新后的统计
        categories = [
            {
                "id": c["id"],
                "name": c["name"],
                "sample_count": c["sample_count"],
                "ok_count": c["ok_count"],
                "ng_count": c["ng_count"],
            }
            for c in result["categories"]
        ]
        return {"task_id": request.task_id, "categories": categories}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/confirm")
async def confirm_classification(
    request: ConfirmRequest,
    req: Request,
    service: AutoClassifyService = Depends(get_service),
):
    """确认分类结果，创建模型并导入数据"""
    client_ip = req.client.host if req.client else "unknown"
    logger.info(
        f"[API] 确认分类: task_id={request.task_id}, "
        f"categories={len(request.categories)}, client={client_ip}"
    )

    try:
        result = await service.confirm_classification(
            task_id=request.task_id,
            categories=[{"id": c.id, "name": c.name, "type": c.type} for c in request.categories],
        )
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"[API] 确认分类失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"确认失败: {str(e)}")


# ─── 历史记录 API ───

@router.get("/history")
async def list_history(
    service: AutoClassifyService = Depends(get_service),
):
    """列出所有历史记录"""
    return await service.list_tasks()


@router.get("/history/{task_id}")
async def get_history_task(
    task_id: str,
    service: AutoClassifyService = Depends(get_service),
):
    """加载历史记录的完整结果"""
    result = await service.get_task_full(task_id)
    if not result:
        raise HTTPException(status_code=404, detail=f"历史记录不存在: {task_id}")
    return result


@router.delete("/history/{task_id}")
async def delete_history_task(
    task_id: str,
    service: AutoClassifyService = Depends(get_service),
):
    """删除历史记录"""
    await service.delete_task(task_id)
    return {"detail": "已删除"}

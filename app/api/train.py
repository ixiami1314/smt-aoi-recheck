from typing import Optional, List
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import get_db
from app.models.schemas import GroupType
from app.services.train_service import TrainService

router = APIRouter(prefix="/api/train", tags=["模型训练"])


class TrainStartRequest(BaseModel):
    group_type: GroupType
    group_id: str
    train_batches: List[str]
    epochs: Optional[int] = 50
    batch_size: Optional[int] = 32
    auto_balance: Optional[bool] = True


def get_service(db: AsyncSession = Depends(get_db)) -> TrainService:
    return TrainService(db)


@router.post("/start")
async def start_training(
    request: TrainStartRequest,
    service: TrainService = Depends(get_service),
):
    """启动训练任务"""
    config = {
        "epochs": request.epochs,
        "batch_size": request.batch_size,
        "auto_balance": request.auto_balance,
    }
    task_id = await service.start_training(
        request.group_type,
        request.group_id,
        request.train_batches,
        config,
    )
    return {"task_id": task_id, "message": "训练任务已启动"}


@router.get("/status/{task_id}")
async def get_status(
    task_id: str,
    service: TrainService = Depends(get_service),
):
    """查询训练状态"""
    try:
        return await service.get_status(task_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.get("/logs/{task_id}")
async def get_logs(
    task_id: str,
    service: TrainService = Depends(get_service),
):
    """获取训练日志"""
    try:
        logs = await service.get_logs(task_id)
        return {"task_id": task_id, "logs": logs}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/stop/{task_id}")
async def stop_training(
    task_id: str,
    service: TrainService = Depends(get_service),
):
    """停止训练"""
    success = await service.stop_training(task_id)
    if success:
        return {"message": "训练已停止"}
    raise HTTPException(status_code=400, detail="无法停止训练")


@router.get("/metrics/{task_id}")
async def get_metrics(
    task_id: str,
    service: TrainService = Depends(get_service),
):
    """获取训练指标"""
    try:
        return await service.get_metrics(task_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

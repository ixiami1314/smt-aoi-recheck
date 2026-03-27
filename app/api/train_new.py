from typing import Optional, List

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import get_db
from app.services.train_service_new import TrainServiceNew
from app.utils.logger import logger, log_training_event

router = APIRouter(prefix="/api/v2/train", tags=["模型训练"])


class TrainStartRequest(BaseModel):
    model_id: int
    batch_ids: List[str]
    epochs: Optional[int] = 50
    batch_size: Optional[int] = 32


def get_service(db: AsyncSession = Depends(get_db)) -> TrainServiceNew:
    return TrainServiceNew(db)


@router.post("/start", status_code=202)
async def start_training(
    request: TrainStartRequest,
    req: Request,
    service: TrainServiceNew = Depends(get_service),
):
    """启动训练任务"""
    client_ip = req.client.host if req.client else "unknown"

    logger.info(
        f"[API] 训练请求: model_id={request.model_id}, "
        f"batches={request.batch_ids}, epochs={request.epochs}, client={client_ip}"
    )

    config = {
        "epochs": request.epochs,
        "batch_size": request.batch_size,
    }

    try:
        task_id = await service.start_training(
            request.model_id,
            request.batch_ids,
            config,
        )

        log_training_event(
            task_id=task_id,
            event="训练任务已启动",
            details={
                "model_id": request.model_id,
                "batch_ids": request.batch_ids,
            }
        )

        return {"task_id": task_id, "message": "训练任务已启动"}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/status/{task_id}")
async def get_status(
    task_id: str,
    service: TrainServiceNew = Depends(get_service),
):
    """查询训练状态"""
    try:
        status = await service.get_status(task_id)
        return status
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/stop/{task_id}")
async def stop_training(
    task_id: str,
    req: Request,
    service: TrainServiceNew = Depends(get_service),
):
    """停止训练"""
    client_ip = req.client.host if req.client else "unknown"
    logger.info(f"[API] 停止训练: task_id={task_id}, client={client_ip}")

    success = await service.stop_training(task_id)
    if success:
        log_training_event(task_id=task_id, event="训练已停止")
        return {"message": "训练已停止"}
    raise HTTPException(status_code=400, detail="无法停止训练")


@router.get("/tasks")
async def list_tasks(
    model_id: Optional[int] = None,
    status: Optional[str] = None,
    limit: int = 50,
    service: TrainServiceNew = Depends(get_service),
):
    """列出训练任务"""
    return await service.list_tasks(
        model_id=model_id,
        status=status,
        limit=limit,
    )

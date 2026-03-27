import time
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import get_db
from app.services.infer_service_new import InferServiceNew
from app.utils.logger import logger, log_inference_event

router = APIRouter(prefix="/api/v2/infer", tags=["模型推理"])


class PredictRequest(BaseModel):
    model_id: int
    image_path: str


class BatchPredictRequest(BaseModel):
    model_id: int
    image_paths: List[str]


def get_service(db: AsyncSession = Depends(get_db)) -> InferServiceNew:
    return InferServiceNew(db)


@router.post("/predict")
async def predict(
    request: PredictRequest,
    req: Request,
    service: InferServiceNew = Depends(get_service),
):
    """单张图片推理

    使用模型的激活版本进行推理。
    如果模型没有激活版本，返回错误。
    """
    start_time = time.time()
    client_ip = req.client.host if req.client else "unknown"
    image_name = Path(request.image_path).name

    logger.info(
        f"[API] 推理请求: image={image_name}, "
        f"model_id={request.model_id}, client={client_ip}"
    )

    try:
        result = await service.predict(
            request.model_id,
            request.image_path,
        )

        duration = (time.time() - start_time) * 1000
        result["total_time_ms"] = round(duration, 2)

        return result
    except ValueError as e:
        logger.error(f"[API] 推理失败: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/batch")
async def batch_predict(
    request: BatchPredictRequest,
    req: Request,
    service: InferServiceNew = Depends(get_service),
):
    """批量推理

    对多张图片进行推理，使用模型的激活版本。
    单张图片失败不会影响其他图片的推理。
    """
    start_time = time.time()
    client_ip = req.client.host if req.client else "unknown"

    logger.info(
        f"[API] 批量推理: count={len(request.image_paths)}, "
        f"model_id={request.model_id}, client={client_ip}"
    )

    results = await service.predict_batch(
        request.model_id,
        request.image_paths,
    )

    duration = (time.time() - start_time) * 1000
    success_count = sum(1 for r in results if "error" not in r)

    logger.info(
        f"[API] 批量推理完成: success={success_count}/{len(request.image_paths)}, "
        f"duration={duration:.2f}ms"
    )

    return {
        "total": len(results),
        "success": success_count,
        "duration_ms": round(duration, 2),
        "results": results,
    }


@router.get("/status/{model_id}")
async def get_infer_status(
    model_id: int,
    service: InferServiceNew = Depends(get_service),
):
    """获取模型推理状态

    返回：
    - 模型基本信息
    - 激活版本信息
    - 可用版本数量
    - 已加载版本数量
    """
    try:
        status = await service.get_infer_status(model_id)
        return status
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.get("/health")
async def health_check():
    """健康检查"""
    return {"status": "ok", "service": "infer"}

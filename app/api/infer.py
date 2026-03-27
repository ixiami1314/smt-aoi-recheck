import time
from pathlib import Path
from typing import List, Optional, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import get_db
from app.services.infer_service import InferService
from app.services.prototype_infer_service import PrototypeInferService
from app.utils.logger import logger, log_inference_event

router = APIRouter(prefix="/api/infer", tags=["模型推理"])


class PredictRequest(BaseModel):
    model_id: int
    image_path: str
    mode: Optional[Literal["yolo", "prototype"]] = "yolo"  # 推理模式
    ok_threshold: Optional[float] = 0.85  # 原型模式OK阈值
    ng_threshold: Optional[float] = 0.80  # 原型模式NG阈值


class BatchPredictRequest(BaseModel):
    model_id: int
    image_paths: List[str]
    mode: Optional[Literal["yolo", "prototype"]] = "yolo"
    ok_threshold: Optional[float] = 0.85
    ng_threshold: Optional[float] = 0.80


def get_service(db: AsyncSession = Depends(get_db)) -> InferService:
    return InferService(db)


def get_prototype_service(db: AsyncSession = Depends(get_db)) -> PrototypeInferService:
    return PrototypeInferService(db)


@router.post("/predict")
async def predict(
    request: PredictRequest,
    req: Request,
    service: InferService = Depends(get_service),
    prototype_service: PrototypeInferService = Depends(get_prototype_service),
):
    """单张图片推理

    支持两种模式:
    - yolo (默认): 使用YOLO模型推理
    - prototype: 使用原型特征匹配推理

    如果模型没有激活版本(对于yolo模式)或没有训练原型(对于prototype模式)，返回错误。
    """
    start_time = time.time()
    client_ip = req.client.host if req.client else "unknown"
    image_name = Path(request.image_path).name

    logger.info(
        f"[API] 推理请求: image={image_name}, "
        f"model_id={request.model_id}, mode={request.mode}, client={client_ip}"
    )

    try:
        if request.mode == "prototype":
            # 使用原型特征匹配模式
            result = await prototype_service.predict(
                request.model_id,
                request.image_path,
                ok_threshold=request.ok_threshold or 0.85,
                ng_threshold=request.ng_threshold or 0.80,
            )
        else:
            # 使用YOLO模型推理
            result = await service.predict(
                request.model_id,
                request.image_path,
            )

        duration = (time.time() - start_time) * 1000
        result["total_time_ms"] = round(duration, 2)
        result["mode"] = request.mode

        log_inference_event(
            model_id=request.model_id,
            image=image_name,
            prediction=result.get("prediction"),
            confidence=result.get("confidence"),
            mode=request.mode,
        )

        return result
    except ValueError as e:
        logger.error(f"[API] 推理失败: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/batch")
async def batch_predict(
    request: BatchPredictRequest,
    req: Request,
    service: InferService = Depends(get_service),
    prototype_service: PrototypeInferService = Depends(get_prototype_service),
):
    """批量推理

    支持两种模式:
    - yolo (默认): 使用YOLO模型推理
    - prototype: 使用原型特征匹配推理

    对多张图片进行推理，单张图片失败不会影响其他图片的推理。
    """
    start_time = time.time()
    client_ip = req.client.host if req.client else "unknown"

    logger.info(
        f"[API] 批量推理: count={len(request.image_paths)}, "
        f"model_id={request.model_id}, mode={request.mode}, client={client_ip}"
    )

    results = []
    for image_path in request.image_paths:
        try:
            if request.mode == "prototype":
                result = await prototype_service.predict(
                    request.model_id,
                    image_path,
                    ok_threshold=request.ok_threshold or 0.85,
                    ng_threshold=request.ng_threshold or 0.80,
                )
            else:
                result = await service.predict(
                    request.model_id,
                    image_path,
                )
            result["image"] = Path(image_path).name
            results.append(result)
        except Exception as e:
            results.append({
                "image": Path(image_path).name,
                "error": str(e),
            })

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
        "mode": request.mode,
        "results": results,
    }


@router.get("/status/{model_id}")
async def get_infer_status(
    model_id: int,
    service: InferService = Depends(get_service),
    prototype_service: PrototypeInferService = Depends(get_prototype_service),
):
    """获取模型推理状态

    返回：
    - 模型基本信息
    - 激活版本信息（YOLO模式）
    - 原型特征信息（Prototype模式）
    - 可用版本数量
    - 已加载版本数量
    """
    try:
        # 获取YOLO模式状态
        yolo_status = await service.get_infer_status(model_id)

        # 获取Prototype模式状态
        try:
            prototype_status = await prototype_service.get_status(model_id)
        except ValueError:
            prototype_status = {
                "ready": False,
                "ok_prototype_count": 0,
                "ng_prototype_count": 0,
            }

        return {
            **yolo_status,
            "prototype": prototype_status,
        }
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.get("/health")
async def health_check():
    """健康检查"""
    return {"status": "ok", "service": "infer"}

from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import get_db
from app.models.schemas import GroupType
from app.services.infer_service import InferService

router = APIRouter(prefix="/api/infer", tags=["模型推理"])


class PredictRequest(BaseModel):
    image_path: str
    group_type: GroupType
    group_id: str
    include_similar: Optional[bool] = False


class BatchPredictRequest(BaseModel):
    image_paths: List[str]
    group_type: GroupType
    group_id: str


class LoadModelRequest(BaseModel):
    group_type: GroupType
    group_id: str


def get_service(db: AsyncSession = Depends(get_db)) -> InferService:
    return InferService(db)


@router.post("/predict")
async def predict(
    request: PredictRequest,
    service: InferService = Depends(get_service),
):
    """单张图片推理"""
    try:
        return await service.predict(
            request.image_path,
            request.group_type,
            request.group_id,
            request.include_similar,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/batch")
async def batch_predict(
    request: BatchPredictRequest,
    service: InferService = Depends(get_service),
):
    """批量推理"""
    return await service.predict_batch(
        request.image_paths,
        request.group_type,
        request.group_id,
    )


@router.get("/models")
async def list_models(
    service: InferService = Depends(get_service),
):
    """列出可用模型"""
    return await service.list_models()


@router.get("/models/{group_type}/{group_id}")
async def get_model_info(
    group_type: GroupType,
    group_id: str,
    service: InferService = Depends(get_service),
):
    """获取指定组的模型信息"""
    result = await service.get_model_info(group_type, group_id)
    if not result:
        raise HTTPException(status_code=404, detail="模型不存在")
    return result


@router.post("/models/load")
async def load_model(
    request: LoadModelRequest,
    service: InferService = Depends(get_service),
):
    """预加载模型"""
    success = await service.load_model(request.group_type, request.group_id)
    if success:
        return {"message": "模型加载成功"}
    raise HTTPException(status_code=404, detail="模型不存在")


@router.post("/models/unload")
async def unload_model(
    request: LoadModelRequest,
    service: InferService = Depends(get_service),
):
    """卸载模型"""
    success = await service.unload_model(request.group_type, request.group_id)
    if success:
        return {"message": "模型已卸载"}
    return {"message": "模型未加载"}

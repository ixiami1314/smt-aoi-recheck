import json
from typing import List
from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import get_db
from app.models.schemas import ModelType, ModelCreate, ModelResponse, ModelCreateNew, ModelResponseNew
from app.services.model_service import ModelService
from app.utils.logger import logger

router = APIRouter(prefix="/api/models", tags=["模型管理"])


def get_service(db: AsyncSession = Depends(get_db)) -> ModelService:
    return ModelService(db)


@router.post("", status_code=201)
async def create_model(
    request: ModelCreateNew,
    req: Request,
    service: ModelService = Depends(get_service),
):
    """创建模型（支持 classification/detection）"""
    client_ip = req.client.host if req.client else "unknown"
    logger.info(
        f"[API] 创建模型: name={request.name}, type={request.type.value}, "
        f"model_type={request.model_type.value}, client={client_ip}"
    )

    try:
        model = await service.create_model(
            name=request.name,
            model_type=request.type.value,
            model_engine_type=request.model_type.value,
            classes=request.classes,
            description=request.description,
        )
        return {
            "id": model.id,
            "name": model.name,
            "type": model.type,
            "model_type": model.model_type or "classification",
            "classes": json.loads(model.classes) if model.classes else None,
            "description": model.description,
            "active_version_id": model.active_version_id,
            "created_at": model.created_at,
            "updated_at": model.updated_at,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("")
async def list_models(service: ModelService = Depends(get_service)):
    """列出所有模型"""
    models = await service.list_models()
    return [
        {
            "id": m.id,
            "name": m.name,
            "type": m.type,
            "model_type": getattr(m, 'model_type', 'classification') or 'classification',
            "classes": json.loads(m.classes) if m.classes else None,
            "description": getattr(m, 'description', None),
            "active_version_id": m.active_version_id,
            "created_at": m.created_at,
            "updated_at": m.updated_at,
        }
        for m in models
    ]


@router.get("/{model_id}")
async def get_model(
    model_id: int,
    service: ModelService = Depends(get_service),
):
    """获取模型详情"""
    model = await service.get_by_id(model_id)
    if not model:
        raise HTTPException(status_code=404, detail="模型不存在")

    return {
        "id": model.id,
        "name": model.name,
        "type": model.type,
        "model_type": getattr(model, 'model_type', 'classification') or 'classification',
        "classes": json.loads(model.classes) if model.classes else None,
        "description": getattr(model, 'description', None),
        "active_version_id": model.active_version_id,
        "created_at": model.created_at,
        "updated_at": model.updated_at,
    }


@router.delete("/{model_id}")
async def delete_model(
    model_id: int,
    req: Request,
    service: ModelService = Depends(get_service),
):
    """删除模型"""
    client_ip = req.client.host if req.client else "unknown"
    logger.info(f"[API] 删除模型: model_id={model_id}, client={client_ip}")

    try:
        success = await service.delete_model(model_id)
        if not success:
            raise HTTPException(status_code=404, detail="模型不存在")
        return {"message": "删除成功"}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import get_db
from app.services.similarity_service_new import SimilarityServiceNew
from app.utils.logger import logger

router = APIRouter(prefix="/api/v2/similarity", tags=["相似度分析"])


class ExtractRequest(BaseModel):
    model_id: int


class SearchRequest(BaseModel):
    image_id: int
    top_k: Optional[int] = 10


class CompareRequest(BaseModel):
    image_id_1: int
    image_id_2: int


def get_service(db: AsyncSession = Depends(get_db)) -> SimilarityServiceNew:
    return SimilarityServiceNew(db)


@router.post("/extract")
async def extract_features(
    request: ExtractRequest,
    req: Request,
    service: SimilarityServiceNew = Depends(get_service),
):
    """提取模型下所有图片的特征"""
    client_ip = req.client.host if req.client else "unknown"
    logger.info(f"[API] 特征提取: model_id={request.model_id}, client={client_ip}")

    try:
        result = await service.extract_features(request.model_id)
        return result
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/search")
async def search_similar(
    request: SearchRequest,
    req: Request,
    service: SimilarityServiceNew = Depends(get_service),
):
    """搜索相似图片"""
    client_ip = req.client.host if req.client else "unknown"
    logger.info(f"[API] 相似搜索: image_id={request.image_id}, top_k={request.top_k}, client={client_ip}")

    try:
        result = await service.search_similar(request.image_id, request.top_k)
        return result
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/compare")
async def compare_images(
    request: CompareRequest,
    req: Request,
    service: SimilarityServiceNew = Depends(get_service),
):
    """比较两张图片相似度"""
    client_ip = req.client.host if req.client else "unknown"
    logger.debug(f"[API] 相似度比较: {request.image_id_1} vs {request.image_id_2}, client={client_ip}")

    try:
        result = await service.compare_images(request.image_id_1, request.image_id_2)
        return result
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

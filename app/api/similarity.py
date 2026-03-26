from typing import Optional
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import get_db
from app.models.schemas import GroupType
from app.services.similarity_service import SimilarityService

router = APIRouter(prefix="/api/similarity", tags=["相似度"])


class ExtractRequest(BaseModel):
    image_id: int


class BatchExtractRequest(BaseModel):
    group_type: GroupType
    group_id: str


class CompareRequest(BaseModel):
    image_id_1: int
    image_id_2: int


class SearchRequest(BaseModel):
    image_id: int
    top_k: int = 10
    group_type: Optional[GroupType] = None
    group_id: Optional[str] = None


class OutliersRequest(BaseModel):
    group_type: GroupType
    group_id: str
    threshold: float = 0.3


def get_service(db: AsyncSession = Depends(get_db)) -> SimilarityService:
    return SimilarityService(db)


@router.post("/extract")
async def extract_features(
    request: ExtractRequest,
    service: SimilarityService = Depends(get_service),
):
    """提取单张图片特征"""
    try:
        return await service.extract_features(request.image_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/batch")
async def batch_extract(
    request: BatchExtractRequest,
    service: SimilarityService = Depends(get_service),
):
    """批量提取特征"""
    return await service.extract_batch(request.group_type, request.group_id)


@router.post("/compare")
async def compare_images(
    request: CompareRequest,
    service: SimilarityService = Depends(get_service),
):
    """比较两张图片相似度"""
    try:
        return await service.compare(request.image_id_1, request.image_id_2)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/search")
async def search_similar(
    request: SearchRequest,
    service: SimilarityService = Depends(get_service),
):
    """搜索相似图片"""
    try:
        return await service.search_similar(
            request.image_id,
            request.top_k,
            request.group_type,
            request.group_id,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.get("/clusters/{group_type}/{group_id}")
async def get_clusters(
    group_type: GroupType,
    group_id: str,
    n_clusters: int = 3,
    service: SimilarityService = Depends(get_service),
):
    """获取聚类结果"""
    return await service.cluster(group_type, group_id, n_clusters)


@router.post("/outliers")
async def detect_outliers(
    request: OutliersRequest,
    service: SimilarityService = Depends(get_service),
):
    """检测异常样本"""
    return await service.detect_outliers(
        request.group_type,
        request.group_id,
        request.threshold,
    )

from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional, List

from pydantic import BaseModel, Field


class GroupType(str, Enum):
    """分组类型"""
    POINT = "point"
    PART = "part"


class DefectType(str, Enum):
    """缺陷类型"""
    XH = "XH"  # 虚焊
    QS = "QS"  # 缺锡
    LT = "LT"  # 连锡
    QJ = "QJ"  # 缺件
    PY = "PY"  # 偏移
    UNKNOWN = "UNKNOWN"


class LabelType(str, Enum):
    """标签类型"""
    OK = "OK"  # 假NG（人工确认正常）
    NG = "NG"  # 真NG（人工确认缺陷）


class ImageMeta(BaseModel):
    """图片元数据"""
    id: Optional[int] = None
    filename: str
    station: str
    point: str
    defect_type: DefectType
    label: LabelType
    part_no: str
    board_no: str
    side: str
    version: str
    file_path: Path
    group_type: GroupType
    group_id: str
    created_at: datetime = Field(default_factory=datetime.now)


class ImageMetaCreate(BaseModel):
    """创建图片元数据"""
    filename: str
    file_path: str


class ImageMetaResponse(BaseModel):
    """图片元数据响应"""
    id: int
    filename: str
    station: str
    point: str
    defect_type: str
    label: str
    part_no: str
    board_no: str
    side: str
    version: str
    file_path: str
    group_type: str
    group_id: str
    created_at: datetime

    class Config:
        from_attributes = True


class ImageListResponse(BaseModel):
    """图片列表响应"""
    total: int
    items: List[ImageMetaResponse]


class ScanRequest(BaseModel):
    """扫描请求"""
    group_type: GroupType
    directory: str


class ScanResponse(BaseModel):
    """扫描响应"""
    scanned: int
    added: int
    skipped: int
    errors: List[str] = []


class StatsResponse(BaseModel):
    """统计数据响应"""
    group_id: str
    group_type: str
    total: int
    ok_count: int
    ng_count: int
    ok_ratio: float
    defect_distribution: dict


class TrainStartRequest(BaseModel):
    """训练启动请求"""
    group_type: GroupType
    group_id: str
    train_batches: List[str]
    epochs: Optional[int] = 50
    batch_size: Optional[int] = 32
    auto_balance: Optional[bool] = True


class TrainStatusResponse(BaseModel):
    """训练状态响应"""
    task_id: str
    status: str
    progress: int
    error_message: Optional[str] = None
    created_at: Optional[datetime] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


class PredictRequest(BaseModel):
    """推理请求"""
    image_path: str
    group_type: GroupType
    group_id: str
    include_similar: Optional[bool] = False


class PredictResponse(BaseModel):
    """推理响应"""
    image: str
    prediction: str
    confidence: float
    probabilities: dict
    defect_type: Optional[str] = None
    model_version: str
    group_type: str
    group_id: str
    similar_cases: Optional[List[dict]] = None
    inference_time_ms: float


class SimilaritySearchRequest(BaseModel):
    """相似度搜索请求"""
    image_id: int
    top_k: int = 10
    group_type: Optional[GroupType] = None
    group_id: Optional[str] = None


class SimilarityCompareRequest(BaseModel):
    """相似度比较请求"""
    image_id_1: int
    image_id_2: int


class ExtractFeaturesRequest(BaseModel):
    """特征提取请求"""
    group_type: GroupType
    group_id: str

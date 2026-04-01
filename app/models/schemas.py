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


# ==================== 新版 API 模型（松耦合架构）====================

class ModelType(str, Enum):
    """模型类型"""
    POINT = "point"
    PART = "part"


class LabelTypeNew(str, Enum):
    """标签类型（新版）"""
    OK = "OK"
    NG = "NG"
    NA = "NA"


class ModelCreate(BaseModel):
    """创建模型请求"""
    name: str
    type: ModelType


class ModelResponse(BaseModel):
    """模型响应"""
    id: int
    name: str
    type: str
    active_version_id: Optional[int]
    created_at: datetime

    class Config:
        from_attributes = True


class ImageImportItem(BaseModel):
    """单个图片导入项"""
    path: str
    label: LabelTypeNew


class ImageImportRequest(BaseModel):
    """批量导入图片请求"""
    model_id: int
    batch_id: str
    images: List[ImageImportItem]


class TrainStartRequestNew(BaseModel):
    """启动训练请求（新版）"""
    model_id: int
    batch_ids: List[str]
    epochs: Optional[int] = 50
    batch_size: Optional[int] = 32


class PredictRequestNew(BaseModel):
    """推理请求（新版）"""
    model_id: int
    image_path: str
    include_similar: Optional[bool] = False


class VersionLoadRequest(BaseModel):
    """版本操作请求"""
    version_id: int


class ModelEngineType(str, Enum):
    """模型引擎类型"""
    CLASSIFICATION = "classification"
    DETECTION = "detection"


class ModelCreateNew(BaseModel):
    """创建模型请求（中间件版）"""
    name: str
    type: ModelType
    model_type: ModelEngineType = ModelEngineType.CLASSIFICATION
    classes: Optional[List[str]] = ["OK", "NG"]
    description: Optional[str] = None


class ModelResponseNew(BaseModel):
    """模型响应（中间件版）"""
    id: int
    name: str
    type: str
    model_type: str
    classes: Optional[List[str]] = None
    description: Optional[str] = None
    active_version_id: Optional[int] = None
    created_at: datetime
    updated_at: Optional[datetime] = None

    class Config:
        from_attributes = True


class PredictResponseClassification(BaseModel):
    """分类推理响应"""
    model_id: int
    model_name: str
    version: int
    prediction: str
    confidence: float
    probabilities: dict
    inference_time_ms: float


class Detection(BaseModel):
    """单个检测结果"""
    class_name: str
    confidence: float
    bbox: List[float]  # [x1, y1, x2, y2]


class PredictResponseDetection(BaseModel):
    """检测推理响应"""
    model_id: int
    model_name: str
    version: int
    detections: List[Detection]
    inference_time_ms: float

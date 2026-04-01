from datetime import datetime

from sqlalchemy import Column, Integer, String, DateTime, Float, Text, Boolean, ForeignKey
from sqlalchemy.types import LargeBinary

from app.models.database import Base


# ==================== 旧版数据模型（已废弃，保留用于数据迁移）====================
# DEPRECATED: 请使用新版的 Model, ModelVersion, ImageRecordNew, TrainingTaskNew
# 这些模型对应的旧 API 仍然保留在 /api/xxx 路由下，待完全迁移后可删除


class ImageRecord(Base):
    """图片记录表"""
    __tablename__ = "images"

    id = Column(Integer, primary_key=True, autoincrement=True)
    filename = Column(String(255), nullable=False, index=True)
    station = Column(String(50), index=True)
    point = Column(String(50), index=True)
    defect_type = Column(String(10), index=True)
    label = Column(String(10), index=True)
    part_no = Column(String(50), index=True)
    board_no = Column(String(100))
    side = Column(String(10))
    version = Column(String(20))
    file_path = Column(String(500), nullable=False)
    group_type = Column(String(20), index=True)  # point / part
    group_id = Column(String(50), index=True)
    feature_vector = Column(Text, nullable=True)  # JSON存储特征向量
    created_at = Column(DateTime, default=datetime.now)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)


class ModelRecord(Base):
    """模型记录表"""
    __tablename__ = "models"

    id = Column(Integer, primary_key=True, autoincrement=True)
    group_type = Column(String(20), nullable=False)
    group_id = Column(String(50), nullable=False)
    version = Column(String(20), nullable=False)
    file_path = Column(String(500), nullable=False)
    config = Column(Text)  # JSON存储训练配置
    metrics = Column(Text)  # JSON存储评估指标
    accuracy = Column(Float)
    precision = Column(Float)
    recall = Column(Float)
    f1_score = Column(Float)
    created_at = Column(DateTime, default=datetime.now)
    is_active = Column(Integer, default=1)  # 是否启用


class TrainTask(Base):
    """训练任务表"""
    __tablename__ = "train_tasks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    task_id = Column(String(50), unique=True, nullable=False)
    group_type = Column(String(20), nullable=False)
    group_id = Column(String(50), nullable=False)
    status = Column(String(20), default="pending")  # pending, running, completed, failed
    progress = Column(Integer, default=0)  # 0-100
    config = Column(Text)  # JSON存储训练配置
    logs = Column(Text)
    error_message = Column(Text)
    model_id = Column(Integer, ForeignKey("models.id"), nullable=True)
    created_at = Column(DateTime, default=datetime.now)
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)


# ==================== 新版数据模型（松耦合架构）====================

class Model(Base):
    """模型表"""
    __tablename__ = "models_new"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(100), nullable=False, unique=True)  # 模型名称，如 "P080"
    type = Column(String(20), nullable=False)  # "point" | "part"
    model_type = Column(String(20), default="classification")  # "classification" | "detection"
    classes = Column(Text, nullable=True)  # JSON: ["OK", "NG"] or ["xuhan", ...]
    description = Column(Text, nullable=True)
    active_version_id = Column(Integer, ForeignKey("model_versions.id"), nullable=True)
    created_at = Column(DateTime, default=datetime.now)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)


class ModelVersion(Base):
    """模型版本表"""
    __tablename__ = "model_versions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_id = Column(Integer, ForeignKey("models_new.id"), nullable=False)
    version = Column(Integer, nullable=False)  # 1, 2, 3...
    status = Column(String(20), default="training")  # training, completed, failed
    file_path = Column(String(500), nullable=True)
    metrics = Column(Text)  # JSON
    is_loaded = Column(Integer, default=0)  # 是否在GPU中
    trained_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.now)


class ImageRecordNew(Base):
    """图片记录表（简化版）"""
    __tablename__ = "images_new"

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_id = Column(Integer, ForeignKey("models_new.id"), nullable=False)
    file_path = Column(String(500), nullable=False)
    label = Column(String(10), nullable=False)  # OK, NG, NA
    batch_id = Column(String(100), nullable=False, index=True)
    feature_vector = Column(Text, nullable=True)
    is_deleted = Column(Boolean, default=False)  # 逻辑删除标记，训练时跳过
    created_at = Column(DateTime, default=datetime.now)


class TrainingTaskNew(Base):
    """训练任务表"""
    __tablename__ = "train_tasks_new"

    id = Column(Integer, primary_key=True, autoincrement=True)
    task_id = Column(String(50), unique=True, nullable=False)
    model_id = Column(Integer, ForeignKey("models_new.id"), nullable=False)
    target_version = Column(Integer, nullable=False)
    batch_ids = Column(Text, nullable=False)  # JSON list
    status = Column(String(20), default="pending")
    progress = Column(Integer, default=0)
    error_message = Column(Text)
    config = Column(Text)
    created_at = Column(DateTime, default=datetime.now)
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)


class ModelPrototype(Base):
    """模型原型特征表 - 存储OK/NG的多个特征原型"""
    __tablename__ = "model_prototypes"

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_id = Column(Integer, ForeignKey("models_new.id"), nullable=False)

    # 原型类型
    prototype_type = Column(String(10), nullable=False)  # "OK" 或 "NG"

    # 聚类信息
    cluster_id = Column(Integer, nullable=False)  # 聚类编号

    # 特征向量 (numpy array 序列化)
    feature_vector = Column(LargeBinary, nullable=False)

    # 统计信息
    sample_count = Column(Integer, default=0)  # 该聚类包含的样本数

    # 代表图（用于可视化）
    representative_image_id = Column(Integer, ForeignKey("images_new.id"), nullable=True)

    # 来源批次
    source_batches = Column(Text, nullable=True)  # JSON list of batch_ids

    # 聚类质量指标
    metrics = Column(Text, nullable=True)  # JSON: {compactness, avg_intra_similarity, spread}

    created_at = Column(DateTime, default=datetime.now)


class ClassifyTask(Base):
    """自动分类任务历史记录"""
    __tablename__ = "classify_tasks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    directory = Column(String(500), nullable=False, unique=True, index=True)
    task_id = Column(String(50), nullable=False)
    recursive = Column(Boolean, default=False)
    total_images = Column(Integer, default=0)
    total_categories = Column(Integer, default=0)
    duration_ms = Column(Float, default=0)
    status = Column(String(20), default="analyzed")  # analyzed / confirmed
    result_json = Column(Text, nullable=False)  # 完整分析结果 JSON
    created_at = Column(DateTime, default=datetime.now)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)

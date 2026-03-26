from datetime import datetime

from sqlalchemy import Column, Integer, String, DateTime, Float, Text, ForeignKey

from app.models.database import Base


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

from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """应用配置"""
    app_name: str = "SMT AOI AI复检系统"
    debug: bool = False

    # 数据目录
    data_dir: Path = Path("/data")

    # 模型存储目录
    base_models_dir: Path = Path("/data/base-models")  # 基础模型缓存目录
    models_dir: Path = Path("/data/models")  # 训练后的版本化模型目录

    # 日志配置
    log_dir: Path = Path("/data/logs")
    log_level: str = "INFO"
    log_max_bytes: int = 10 * 1024 * 1024  # 10MB
    log_backup_count: int = 5

    # 数据库
    database_url: str = "sqlite+aiosqlite:////data/metadata.db"

    # 模型配置
    default_model: str = "yolov8n-cls.pt"
    feature_model: str = "resnet50"
    max_gpu_models: int = 5
    img_size: int = 224

    # 训练配置
    default_epochs: int = 50
    default_batch_size: int = 32

    class Config:
        env_file = ".env"


settings = Settings()

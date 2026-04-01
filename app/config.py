import os
from pathlib import Path
from pydantic_settings import BaseSettings


# 默认数据目录：优先使用环境变量DATA_DIR
DEFAULT_DATA_DIR = os.environ.get("DATA_DIR", "/data")


class Settings(BaseSettings):
    """应用配置"""
    app_name: str = "SMT AOI AI复检系统"
    debug: bool = False

    # 数据目录 - 支持环境变量覆盖
    data_dir: Path = Path(DEFAULT_DATA_DIR)

    # 模型存储目录 - 基于data_dir派生
    @property
    def base_models_dir(self) -> Path:
        return self.data_dir / "base-models"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    # 日志配置
    @property
    def log_dir(self) -> Path:
        return self.data_dir / "logs"

    log_level: str = "INFO"
    log_max_bytes: int = 10 * 1024 * 1024  # 10MB
    log_backup_count: int = 5

    # 数据库 - 支持环境变量覆盖
    database_url: str = f"sqlite+aiosqlite:///{DEFAULT_DATA_DIR}/metadata.db"

    # 模型配置
    default_model: str = "yolov8l-cls.pt"
    feature_model: str = "yolov8n-cls.pt"
    max_gpu_models: int = 5
    img_size: int = 224

    # 训练配置
    default_epochs: int = 50
    default_batch_size: int = 32

    # API 认证（逗号分隔的 API Key 列表，为空则不启用认证）
    api_keys: str = ""  # 逗号分隔，如 "key1,key2,key3"

    # 检测模型配置
    base_detection_model: str = "yolov8n.pt"
    max_detection_models: int = 2

    @property
    def api_key_list(self) -> list[str]:
        """解析 API Key 列表"""
        if not self.api_keys:
            return []
        return [k.strip() for k in self.api_keys.split(",") if k.strip()]

    @property
    def auth_enabled(self) -> bool:
        """认证是否启用"""
        return len(self.api_key_list) > 0

    class Config:
        env_file = ".env"


settings = Settings()

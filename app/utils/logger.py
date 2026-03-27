import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from datetime import datetime

from app.config import settings


def setup_logger(name: str = "smt-aoi") -> logging.Logger:
    """配置日志器，同时输出到控制台和文件"""
    logger = logging.getLogger(name)

    # 设置日志级别
    log_level = logging.DEBUG if settings.debug else getattr(logging, settings.log_level.upper(), logging.INFO)
    logger.setLevel(log_level)

    # 日志格式
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # 控制台处理器
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)

    # 文件处理器
    file_handlers = []
    try:
        # 确保日志目录存在
        log_dir = settings.log_dir
        log_dir.mkdir(parents=True, exist_ok=True)

        # 主日志文件（所有日志）
        main_log_file = log_dir / "app.log"
        file_handler = RotatingFileHandler(
            main_log_file,
            maxBytes=settings.log_max_bytes,
            backupCount=settings.log_backup_count,
            encoding="utf-8"
        )
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        file_handlers.append(file_handler)

        # 错误日志文件（仅错误）
        error_log_file = log_dir / "error.log"
        error_handler = RotatingFileHandler(
            error_log_file,
            maxBytes=settings.log_max_bytes,
            backupCount=settings.log_backup_count,
            encoding="utf-8"
        )
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(formatter)
        file_handlers.append(error_handler)

    except Exception as e:
        # 如果无法创建文件日志，仅使用控制台
        print(f"警告: 无法创建日志文件 - {e}", file=sys.stderr)

    # 添加处理器（避免重复添加）
    if not logger.handlers:
        logger.addHandler(console_handler)
        for handler in file_handlers:
            logger.addHandler(handler)

    return logger


def get_logger(module_name: str = None) -> logging.Logger:
    """获取日志器

    Args:
        module_name: 模块名称，如 'data_service'，会创建 'smt-aoi.data_service' 的子日志器

    Returns:
        配置好的日志器
    """
    if module_name:
        return logging.getLogger(f"smt-aoi.{module_name}")
    return logging.getLogger("smt-aoi")


# 全局日志器
logger = setup_logger()


# 便捷函数
def log_api_request(method: str, path: str, status_code: int, duration_ms: float, client_ip: str = None):
    """记录API请求日志"""
    client_info = f" [{client_ip}]" if client_ip else ""
    logger.info(f"API{client_info} {method} {path} - {status_code} - {duration_ms:.2f}ms")


def log_training_event(task_id: str, event: str, details: dict = None):
    """记录训练事件日志"""
    detail_str = f" - {details}" if details else ""
    logger.info(f"[TRAIN] {task_id}: {event}{detail_str}")


def log_inference_event(
    model_id: int,
    image: str,
    prediction: str,
    confidence: float,
    mode: str = "yolo",
    duration_ms: float = None,
):
    """记录推理事件日志"""
    msg = f"[INFER] model={model_id} image={image}: {prediction} ({confidence:.2%}) mode={mode}"
    if duration_ms is not None:
        msg += f" - {duration_ms:.2f}ms"
    logger.info(msg)


def log_data_event(event: str, count: int = None, details: dict = None):
    """记录数据事件日志"""
    parts = [event]
    if count is not None:
        parts.append(f"count={count}")
    if details:
        parts.append(str(details))
    logger.info(f"[DATA] {' - '.join(parts)}")


def log_similarity_event(event: str, image_id: int = None, similarity: float = None):
    """记录相似度事件日志"""
    parts = [event]
    if image_id is not None:
        parts.append(f"image_id={image_id}")
    if similarity is not None:
        parts.append(f"similarity={similarity:.4f}")
    logger.info(f"[SIM] {' - '.join(parts)}")

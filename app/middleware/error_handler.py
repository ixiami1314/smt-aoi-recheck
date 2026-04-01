from fastapi import Request
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError

from app.utils.logger import logger


class AppError(Exception):
    """应用层统一错误"""
    def __init__(self, code: str, message: str, status_code: int = 400, detail=None):
        self.code = code
        self.message = message
        self.status_code = status_code
        self.detail = detail
        super().__init__(message)


# 预定义错误
class NotFoundError(AppError):
    def __init__(self, resource: str, resource_id=None):
        msg = f"{resource}不存在" if resource_id is None else f"{resource} ID {resource_id} 不存在"
        super().__init__("NOT_FOUND", msg, 404)


class NoActiveVersionError(AppError):
    def __init__(self, model_id: int):
        super().__init__("NO_ACTIVE_VERSION", f"模型 ID {model_id} 无激活版本，请先激活一个版本", 400)


class VersionNotLoadedError(AppError):
    def __init__(self, version_id: int):
        super().__init__("VERSION_NOT_LOADED", f"版本 {version_id} 未加载，请先加载版本", 400)


class TrainingInProgressError(AppError):
    def __init__(self, task_id: str):
        super().__init__("TRAINING_IN_PROGRESS", f"训练任务 {task_id} 进行中", 409)


class InsufficientDataError(AppError):
    def __init__(self, message: str = "训练数据不足"):
        super().__init__("INSUFFICIENT_DATA", message, 400)


def format_error(code: str, message: str, detail=None) -> dict:
    """格式化错误响应"""
    return {
        "error": {
            "code": code,
            "message": message,
            "detail": detail,
        }
    }


async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
    """处理 AppError"""
    logger.warning(f"[ERROR] {exc.code}: {exc.message}")
    return JSONResponse(
        status_code=exc.status_code,
        content=format_error(exc.code, exc.message, exc.detail),
    )


async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """处理请求验证错误"""
    errors = exc.errors()
    detail = [{"field": e.get("loc", []), "msg": e.get("msg", "")} for e in errors]
    logger.warning(f"[ERROR] 请求验证失败: {errors}")
    return JSONResponse(
        status_code=422,
        content=format_error("VALIDATION_ERROR", "请求参数验证失败", detail),
    )


async def generic_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """处理未捕获的异常"""
    logger.error(f"[ERROR] 未捕获异常: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content=format_error("INTERNAL_ERROR", "服务器内部错误"),
    )

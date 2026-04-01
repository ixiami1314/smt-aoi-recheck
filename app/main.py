from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from sqlalchemy import text

from app.config import settings
from app.api import data, similarity, train, infer, models, versions, prototypes, auto_classify
from app.models.database import init_db
from app.middleware.auth import APIKeyMiddleware
from app.middleware.error_handler import AppError, app_error_handler, validation_error_handler, generic_error_handler

app = FastAPI(
    title=settings.app_name,
    version="0.3.0",
    description="SMT AOI AI复检系统 - 基于YOLO的NG图片智能复检（松耦合架构）",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(APIKeyMiddleware)

# 注册路由
app.include_router(models.router)
app.include_router(versions.router)
app.include_router(data.router)
app.include_router(train.router)
app.include_router(infer.router)
app.include_router(similarity.router)
app.include_router(prototypes.router)
app.include_router(auto_classify.router)

app.add_exception_handler(AppError, app_error_handler)
app.add_exception_handler(RequestValidationError, validation_error_handler)
app.add_exception_handler(Exception, generic_error_handler)


@app.on_event("startup")
async def startup():
    """启动时初始化数据库"""
    await init_db()


@app.get("/api/system/health")
async def health_check():
    """健康检查（免认证）"""
    db_ok = True
    try:
        from app.models.database import engine
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
    except Exception:
        db_ok = False

    gpu_available = False
    try:
        import torch
        gpu_available = torch.cuda.is_available()
    except ImportError:
        pass

    return {
        "status": "healthy" if db_ok else "degraded",
        "version": "0.3.0",
        "db_ok": db_ok,
        "gpu_available": gpu_available,
    }


@app.get("/api/system/gpu")
async def gpu_status():
    """GPU状态"""
    try:
        import torch
        return {
            "cuda_available": torch.cuda.is_available(),
            "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
    except ImportError:
        return {
            "cuda_available": False,
            "device_count": 0,
            "device_name": None,
            "error": "torch not installed",
        }


@app.get("/api/system/info")
async def system_info():
    """系统信息"""
    import platform
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "app_version": "0.3.0",
        "data_dir": str(settings.data_dir),
    }

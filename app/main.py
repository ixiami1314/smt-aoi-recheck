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
    """GPU 状态"""
    try:
        import torch
        if not torch.cuda.is_available():
            return {"cuda_available": False}

        total_mem = torch.cuda.get_device_properties(0).total_memory
        used_mem = torch.cuda.memory_allocated(0)
        return {
            "cuda_available": True,
            "device_count": torch.cuda.device_count(),
            "device_name": torch.cuda.get_device_name(0),
            "total_memory_mb": round(total_mem / 1024 / 1024),
            "used_memory_mb": round(used_mem / 1024 / 1024),
            "memory_usage_pct": round(used_mem / total_mem * 100, 1) if total_mem > 0 else 0,
        }
    except ImportError:
        return {"cuda_available": False, "error": "torch not installed"}


@app.get("/api/system/info")
async def system_info():
    """系统信息"""
    import platform
    import shutil

    disk = shutil.disk_usage(str(settings.data_dir))
    from app.core.classifier import get_model_manager

    return {
        "app_version": "0.3.0",
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "data_dir": str(settings.data_dir),
        "disk_total_gb": round(disk.total / 1024**3, 1),
        "disk_used_gb": round(disk.used / 1024**3, 1),
        "disk_usage_pct": round(disk.used / disk.total * 100, 1),
        "loaded_models": len(get_model_manager().list_loaded()),
        "auth_enabled": settings.auth_enabled,
    }


@app.get("/api/system/metrics")
async def get_metrics():
    """推理指标"""
    from app.middleware.metrics import inference_metrics
    return inference_metrics.get_metrics()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.api import data, similarity, train, infer
from app.models.database import init_db

app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="SMT AOI AI复检系统 - 基于YOLO的NG图片智能复检",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(data.router)
app.include_router(similarity.router)
app.include_router(train.router)
app.include_router(infer.router)

# 新版 API（v2）
from app.api.models import router as models_router
from app.api.versions import router as versions_router

app.include_router(models_router)
app.include_router(versions_router)

# 新版 API（v2）- 数据和训练
from app.api.data_new import router as data_new_router
from app.api.train_new import router as train_new_router

app.include_router(data_new_router)
app.include_router(train_new_router)

# 新版 API（v2）- 推理
from app.api.infer_new import router as infer_new_router

app.include_router(infer_new_router)

# 新版 API（v2）- 相似度分析
from app.api.similarity_new import router as similarity_new_router

app.include_router(similarity_new_router)


@app.on_event("startup")
async def startup():
    """启动时初始化数据库"""
    await init_db()


@app.get("/api/health")
async def health_check():
    """健康检查"""
    return {"status": "ok", "version": "0.1.0"}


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
        "app_version": "0.1.0",
        "data_dir": str(settings.data_dir),
    }

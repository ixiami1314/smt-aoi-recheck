# 中间件架构重构 Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 将 SMT AOI 复检系统重构为中间件，对上层 MES 系统提供模型生成、训练和推理服务（分类 + 目标检测）

**Architecture:** 在现有三层架构（API → Service → Core）上服务化重构。新增 API Key 认证中间件、统一推理引擎接口（InferenceEngine ABC）、数据库模型扩展（model_type/classes 字段）。5 个 Phase 渐进改造。

**Tech Stack:** Python 3.10, FastAPI, SQLAlchemy async, YOLOv8 (ultralytics), SQLite (WAL mode)

---

## Phase 1: 基础设施（API 认证 + 错误处理 + SQLite WAL）

### Task 1: 扩展配置项

**Files:**
- Modify: `app/config.py`

**Step 1: 添加新配置项到 Settings 类**

在 `app/config.py` 的 `Settings` 类中，在 `default_batch_size` 之后添加：

```python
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
```

**Step 2: 验证配置加载**

Run: `cd /Users/junwei/workspace-wujia/smt-aoi-recheck && python -c "from app.config import settings; print(f'auth_enabled={settings.auth_enabled}, keys={settings.api_key_list}')"`
Expected: `auth_enabled=False, keys=[]`

**Step 3: Commit**

```bash
git add app/config.py
git commit -m "feat: 添加中间件配置项（api_keys, detection_model）"
```

---

### Task 2: 创建 API Key 认证中间件

**Files:**
- Create: `app/middleware/__init__.py`
- Create: `app/middleware/auth.py`

**Step 1: 创建 middleware 包**

创建 `app/middleware/__init__.py`（空文件）。

**Step 2: 创建认证中间件**

创建 `app/middleware/auth.py`：

```python
from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from app.config import settings


# 不需要认证的路径
PUBLIC_PATHS = {
    "/api/system/health",
    "/docs",
    "/openapi.json",
    "/redoc",
}


class APIKeyMiddleware(BaseHTTPMiddleware):
    """API Key 认证中间件"""

    async def dispatch(self, request: Request, call_next):
        # 未启用认证，直接放行
        if not settings.auth_enabled:
            return await call_next(request)

        # 公开路径放行
        if request.url.path in PUBLIC_PATHS:
            return await call_next(request)

        # 静态文件和前端资源放行
        if request.url.path.startswith(("/assets/", "/favicon")):
            return await call_next(request)

        # 检查 API Key
        api_key = request.headers.get("X-API-Key")
        if not api_key or api_key not in settings.api_key_list:
            return JSONResponse(
                status_code=401,
                content={
                    "error": {
                        "code": "UNAUTHORIZED",
                        "message": "无效的 API Key",
                        "detail": "请在请求头中提供有效的 X-API-Key",
                    }
                },
            )

        return await call_next(request)
```

**Step 3: 验证中间件可导入**

Run: `cd /Users/junwei/workspace-wujia/smt-aoi-recheck && python -c "from app.middleware.auth import APIKeyMiddleware; print('OK')"`
Expected: `OK`

**Step 4: Commit**

```bash
git add app/middleware/
git commit -m "feat: 添加 API Key 认证中间件"
```

---

### Task 3: 创建统一错误处理器

**Files:**
- Create: `app/middleware/error_handler.py`

**Step 1: 创建错误处理器**

创建 `app/middleware/error_handler.py`：

```python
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
```

**Step 2: 验证可导入**

Run: `cd /Users/junwei/workspace-wujia/smt-aoi-recheck && python -c "from app.middleware.error_handler import AppError, NotFoundError; print('OK')"`
Expected: `OK`

**Step 3: Commit**

```bash
git add app/middleware/error_handler.py
git commit -m "feat: 添加统一错误处理器和预定义错误类型"
```

---

### Task 4: 注册中间件和错误处理器到 main.py

**Files:**
- Modify: `app/main.py`

**Step 1: 修改 main.py**

在 `app/main.py` 中：

1. 添加导入（文件顶部）：
```python
from app.middleware.auth import APIKeyMiddleware
from app.middleware.error_handler import (
    AppError, app_error_handler,
    RequestValidationError, validation_error_handler,
    generic_error_handler,
)
```

2. 在 CORS middleware 之后添加认证中间件：
```python
app.add_middleware(APIKeyMiddleware)
```

3. 在路由注册之后、`@app.on_event("startup")` 之前添加错误处理器注册：
```python
app.add_exception_handler(AppError, app_error_handler)
app.add_exception_handler(RequestValidationError, validation_error_handler)
app.add_exception_handler(Exception, generic_error_handler)
```

4. 修改健康检查端点路径从 `/api/health` 改为 `/api/system/health`（与设计文档一致），并增加数据库和GPU检查：
```python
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
```

5. 更新版本号为 `0.3.0`

**Step 2: 验证 app 可启动**

Run: `cd /Users/junwei/workspace-wujia/smt-aoi-recheck && python -c "from app.main import app; print(f'Routes: {len(app.routes)}'); print('OK')"`
Expected: 输出路由数量和 `OK`

**Step 3: Commit**

```bash
git add app/main.py
git commit -m "feat: 注册认证中间件和统一错误处理器"
```

---

### Task 5: 启用 SQLite WAL 模式

**Files:**
- Modify: `app/models/database.py`

**Step 1: 在 init_db 中添加 WAL 设置**

在 `app/models/database.py` 的 `init_db` 函数中，在 `Base.metadata.create_all` 之后添加 WAL 模式设置：

```python
async def init_db():
    """初始化数据库"""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

        # 启用 WAL 模式（支持并发读写）
        from sqlalchemy import text
        await conn.execute(text("PRAGMA journal_mode=WAL"))
        await conn.execute(text("PRAGMA busy_timeout=5000"))

        # 为已有表添加新列（安全忽略已存在的列）
        def _migrate(sync_conn):
            from sqlalchemy import inspect as sa_inspect
            inspector = sa_inspect(sync_conn)
            if 'images_new' in inspector.get_table_names():
                cols = [c['name'] for c in inspector.get_columns('images_new')]
                if 'is_deleted' not in cols:
                    sync_conn.execute(text(
                        "ALTER TABLE images_new ADD COLUMN is_deleted BOOLEAN DEFAULT 0"
                    ))
            # 新增: models_new 表的迁移
            if 'models_new' in inspector.get_table_names():
                cols = [c['name'] for c in inspector.get_columns('models_new')]
                if 'model_type' not in cols:
                    sync_conn.execute(text(
                        "ALTER TABLE models_new ADD COLUMN model_type VARCHAR(20) DEFAULT 'classification'"
                    ))
                if 'classes' not in cols:
                    sync_conn.execute(text(
                        "ALTER TABLE models_new ADD COLUMN classes TEXT"
                    ))
                if 'description' not in cols:
                    sync_conn.execute(text(
                        "ALTER TABLE models_new ADD COLUMN description TEXT"
                    ))
        await conn.run_sync(_migrate)
```

**Step 2: 验证数据库初始化**

Run: `cd /Users/junwei/workspace-wujia/smt-aoi-recheck && python -c "
import asyncio
from app.models.database import init_db
asyncio.run(init_db())
print('DB init OK')
"`
Expected: `DB init OK`

**Step 3: Commit**

```bash
git add app/models/database.py
git commit -m "feat: 启用 SQLite WAL 模式，添加模型表迁移"
```

---

## Phase 2: 模型类型扩展（支持 detection）

### Task 6: 扩展 Model 数据库模型

**Files:**
- Modify: `app/models/db_models.py`

**Step 1: 修改 Model 类（约第 76-85 行）**

在 `Model` 类中添加新字段，将现有的 `__tablename__ = "models_new"` 保持不变：

```python
class Model(Base):
    """模型表"""
    __tablename__ = "models_new"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(100), nullable=False, unique=True)
    type = Column(String(20), nullable=False)  # "point" | "part"
    model_type = Column(String(20), default="classification")  # "classification" | "detection"
    classes = Column(Text, nullable=True)  # JSON: ["OK", "NG"] 或 ["xuhan", ...]
    description = Column(Text, nullable=True)
    active_version_id = Column(Integer, ForeignKey("model_versions.id"), nullable=True)
    created_at = Column(DateTime, default=datetime.now)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)
```

**Step 2: Commit**

```bash
git add app/models/db_models.py
git commit -m "feat: Model 表新增 model_type/classes/description 字段"
```

---

### Task 7: 扩展 Schema 定义

**Files:**
- Modify: `app/models/schemas.py`

**Step 1: 添加新的枚举和 Schema**

在 `app/models/schemas.py` 文件末尾（`class VersionLoadRequest` 之后）添加：

```python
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
```

**Step 2: Commit**

```bash
git add app/models/schemas.py
git commit -m "feat: 添加中间件版 Schema（ModelCreateNew, 检测响应）"
```

---

### Task 8: 创建 InferenceEngine 基类

**Files:**
- Create: `app/core/engine.py`

**Step 1: 创建推理引擎基类**

创建 `app/core/engine.py`：

```python
from abc import ABC, abstractmethod
from typing import Any, Dict, List


class InferenceEngine(ABC):
    """推理引擎基类，分类和检测共用此接口"""

    @abstractmethod
    def load(self, model_path: str) -> None:
        """加载模型到内存/GPU"""

    @abstractmethod
    def unload(self) -> None:
        """释放模型，回收显存"""

    @abstractmethod
    def predict(self, image_path: str) -> Dict[str, Any]:
        """单张推理，返回引擎特定的结果字典"""

    @abstractmethod
    def predict_batch(self, image_paths: List[str]) -> List[Dict[str, Any]]:
        """批量推理"""

    @property
    @abstractmethod
    def engine_type(self) -> str:
        """引擎类型标识：'classification' 或 'detection'"""
```

**Step 2: Commit**

```bash
git add app/core/engine.py
git commit -m "feat: 添加 InferenceEngine 基类"
```

---

### Task 9: 重构 YOLOClassifier 实现 InferenceEngine

**Files:**
- Modify: `app/core/classifier.py`

**Step 1: 修改 YOLOClassifier 类**

修改 `app/core/classifier.py`，让 `YOLOClassifier` 实现 `InferenceEngine` 接口：

1. 添加导入：
```python
from app.core.engine import InferenceEngine
```

2. 修改类声明为 `class YOLOClassifier(InferenceEngine):`

3. 添加 `engine_type` 属性：
```python
    @property
    def engine_type(self) -> str:
        return "classification"
```

4. 现有的 `load()`, `unload()`, `predict()`, `predict_batch()` 方法签名已兼容，无需修改方法体。

**Step 2: 验证兼容性**

Run: `cd /Users/junwei/workspace-wujia/smt-aoi-recheck && python -c "
from app.core.classifier import YOLOClassifier
from app.core.engine import InferenceEngine
assert issubclass(YOLOClassifier, InferenceEngine)
print('OK')
"`
Expected: `OK`

**Step 3: Commit**

```bash
git add app/core/classifier.py
git commit -m "refactor: YOLOClassifier 实现 InferenceEngine 接口"
```

---

### Task 10: 改造 ModelManager 支持多引擎

**Files:**
- Modify: `app/core/classifier.py`（ModelManager 部分）

**Step 1: 重写 ModelManager**

替换 `app/core/classifier.py` 中的 `ModelManager` 类（约第 98-157 行）：

```python
class ModelManager:
    """统一的模型缓存管理，支持分类和检测引擎"""

    def __init__(self, max_models: int = 5):
        self.max_models = max_models
        self._engines: OrderedDict[str, InferenceEngine] = OrderedDict()

    def get_engine(
        self,
        model_key: str,
        model_path: str,
        engine_type: str = "classification",
    ) -> InferenceEngine:
        """获取引擎（如未加载则加载）"""
        if model_key in self._engines:
            self._engines.move_to_end(model_key)
            return self._engines[model_key]

        # LRU 淘汰
        while len(self._engines) >= self.max_models:
            oldest_key = next(iter(self._engines))
            self._engines[oldest_key].unload()
            del self._engines[oldest_key]
            logger.info(f"LRU卸载引擎: {oldest_key}")

        # 根据类型创建引擎
        if engine_type == "detection":
            engine = YOLODetector(model_path)
        else:
            engine = YOLOClassifier(model_path)
        engine.load()
        self._engines[model_key] = engine

        return engine

    def load_engine(
        self,
        model_key: str,
        model_path: str,
        engine_type: str = "classification",
    ) -> InferenceEngine:
        """显式加载引擎"""
        if model_key in self._engines:
            self._engines.move_to_end(model_key)
            return self._engines[model_key]
        return self.get_engine(model_key, model_path, engine_type)

    def unload_engine(self, model_key: str) -> bool:
        """卸载指定引擎"""
        if model_key in self._engines:
            self._engines[model_key].unload()
            del self._engines[model_key]
            return True
        return False

    def list_loaded(self) -> List[str]:
        """列出已加载的引擎"""
        return list(self._engines.keys())

    # 保留旧接口兼容性（逐步废弃）
    def get_model(self, group_type: str, group_id: str, model_path: str) -> YOLOClassifier:
        """兼容旧接口"""
        key = f"{group_type}_{group_id}"
        return self.get_engine(key, model_path, "classification")

    def unload_model(self, group_type: str, group_id: str) -> bool:
        """兼容旧接口"""
        key = f"{group_type}_{group_id}"
        return self.unload_engine(key)


# 全局模型管理器
_manager: Optional[ModelManager] = None


def get_model_manager(max_models: int = 5) -> ModelManager:
    """获取全局模型管理器"""
    global _manager
    if _manager is None:
        _manager = ModelManager(max_models)
    return _manager
```

**Step 2: Commit**

```bash
git add app/core/classifier.py
git commit -m "refactor: ModelManager 支持多引擎（分类/检测）"
```

---

### Task 11: 创建 YOLODetector 检测引擎

**Files:**
- Create: `app/core/detector.py`

**Step 1: 创建检测引擎**

创建 `app/core/detector.py`：

```python
import time
from typing import Optional, Dict, Any, List

import torch
from ultralytics import YOLO

from app.core.engine import InferenceEngine
from app.utils.logger import logger


class YOLODetector(InferenceEngine):
    """YOLO 目标检测引擎"""

    def __init__(self, model_path: str, device: Optional[str] = None):
        self.model_path = model_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.class_names: List[str] = []

    @property
    def engine_type(self) -> str:
        return "detection"

    def load(self, model_path: str = None) -> None:
        """加载检测模型"""
        path = model_path or self.model_path
        if self.model is None:
            logger.info(f"加载检测模型: {path}")
            self.model = YOLO(path)
            self.model.to(self.device)
            if hasattr(self.model, "names"):
                self.class_names = list(self.model.names.values())

    def unload(self) -> None:
        """卸载检测模型"""
        if self.model is not None:
            del self.model
            self.model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info(f"卸载检测模型: {self.model_path}")

    def predict(self, image_path: str, conf_threshold: float = 0.25) -> Dict[str, Any]:
        """执行检测推理

        Returns:
            {
                "detections": [{"class": str, "confidence": float, "bbox": [x1,y1,x2,y2]}],
                "inference_time_ms": float,
            }
        """
        self.load()

        start_time = time.time()
        results = self.model(image_path, verbose=False, conf=conf_threshold)
        elapsed = (time.time() - start_time) * 1000

        result = results[0]
        detections = []

        if result.boxes is not None:
            boxes = result.boxes
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i])
                conf = float(boxes.conf[i])
                bbox = boxes.xyxy[i].cpu().tolist()  # [x1, y1, x2, y2]
                class_name = self.class_names[cls_id] if cls_id < len(self.class_names) else str(cls_id)

                detections.append({
                    "class": class_name,
                    "confidence": round(conf, 4),
                    "bbox": [round(v, 1) for v in bbox],
                })

        return {
            "detections": detections,
            "inference_time_ms": round(elapsed, 2),
        }

    def predict_batch(self, image_paths: List[str], conf_threshold: float = 0.25) -> List[Dict[str, Any]]:
        """批量检测推理"""
        return [self.predict(p, conf_threshold) for p in image_paths]
```

**Step 2: 验证可导入**

Run: `cd /Users/junwei/workspace-wujia/smt-aoi-recheck && python -c "
from app.core.detector import YOLODetector
from app.core.engine import InferenceEngine
assert issubclass(YOLODetector, InferenceEngine)
print('OK')
"`
Expected: `OK`

**Step 3: Commit**

```bash
git add app/core/detector.py
git commit -m "feat: 添加 YOLODetector 目标检测引擎"
```

---

### Task 12: 修改 ModelService 支持 model_type/classes

**Files:**
- Modify: `app/services/model_service.py`

**Step 1: 修改 create_model 方法**

在 `app/services/model_service.py` 中：

1. 添加导入：
```python
import json
from typing import Optional, List
```

2. 修改 `create_model` 方法签名和实现：
```python
    async def create_model(
        self,
        name: str,
        model_type: str,
        model_engine_type: str = "classification",
        classes: Optional[List[str]] = None,
        description: Optional[str] = None,
    ) -> Model:
        """创建模型"""
        existing = await self.get_by_name(name)
        if existing:
            raise ValueError(f"模型名称已存在: {name}")

        model = Model(
            name=name,
            type=model_type,
            model_type=model_engine_type,
            classes=json.dumps(classes or ["OK", "NG"]),
            description=description,
        )
        self.db.add(model)
        await self.db.commit()
        await self.db.refresh(model)
        return model
```

**Step 2: Commit**

```bash
git add app/services/model_service.py
git commit -m "feat: ModelService 支持 model_type/classes/description"
```

---

### Task 13: 修改模型 API 端点

**Files:**
- Modify: `app/api/models.py`

**Step 1: 更新创建模型端点**

修改 `app/api/models.py`：

1. 替换 import 行为：
```python
from app.models.schemas import ModelCreateNew, ModelResponseNew
```

2. 替换 `create_model` 端点：
```python
@router.post("", response_model=ModelResponseNew, status_code=201)
async def create_model(
    request: ModelCreateNew,
    req: Request,
    service: ModelService = Depends(get_service),
):
    """创建模型（支持 classification/detection）"""
    client_ip = req.client.host if req.client else "unknown"
    logger.info(
        f"[API] 创建模型: name={request.name}, type={request.type.value}, "
        f"model_type={request.model_type.value}, client={client_ip}"
    )

    try:
        model = await service.create_model(
            name=request.name,
            model_type=request.type.value,
            model_engine_type=request.model_type.value,
            classes=request.classes,
            description=request.description,
        )
        return ModelResponseNew(
            id=model.id,
            name=model.name,
            type=model.type,
            model_type=model.model_type or "classification",
            classes=json.loads(model.classes) if model.classes else None,
            description=model.description,
            active_version_id=model.active_version_id,
            created_at=model.created_at,
            updated_at=model.updated_at,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
```

3. 添加 `import json` 到文件顶部。

4. 更新 `list_models` 和 `get_model` 的返回格式，包含 `model_type`, `classes`, `description` 字段。

**Step 2: Commit**

```bash
git add app/api/models.py
git commit -m "feat: 模型 API 支持创建分类/检测模型"
```

---

### Task 14: 修改推理服务使用 InferenceEngine

**Files:**
- Modify: `app/services/infer_service.py`
- Modify: `app/services/version_service.py`

**Step 1: 修改 InferService**

在 `app/services/infer_service.py` 中：

1. 修改 `predict` 方法，根据 `model.model_type` 获取对应引擎：

```python
    async def predict(self, model_id: int, image_path: str) -> Dict[str, Any]:
        start_time = time.time()
        model, version = await self._get_active_version(model_id)

        if not version:
            raise ValueError(f"模型无激活版本，请先激活一个版本: model_id={model_id}")
        if not version.is_loaded:
            raise ValueError(f"版本未加载，请先加载版本: version_id={version.id}")
        if not version.file_path:
            raise ValueError(f"版本模型文件不存在: version_id={version.id}")

        engine_type = getattr(model, 'model_type', 'classification') or 'classification'
        model_key = f"{model.name}_v{version.version}"
        engine = self.model_manager.get_engine(model_key, version.file_path, engine_type)

        result = engine.predict(image_path)

        duration = (time.time() - start_time) * 1000

        result["model_id"] = model_id
        result["model_name"] = model.name
        result["model_type"] = engine_type
        result["version"] = version.version
        result["inference_time_ms"] = round(duration, 2)

        log_inference_event(
            model_id=model_id,
            image=Path(image_path).name,
            prediction=result.get("prediction", ""),
            confidence=result.get("confidence", 0),
            mode=engine_type,
            duration_ms=duration,
        )

        return result
```

**Step 2: 修改 VersionService**

在 `app/services/version_service.py` 的 `load_version` 方法中，传递 `model_type` 给 ModelManager：

修改 `load_version` 中的 `self.model_manager.get_model(...)` 调用为：
```python
        engine_type = getattr(model, 'model_type', 'classification') or 'classification'
        model_key = f"{model.name}_v{version.version}"
        self.model_manager.load_engine(model_key, version.file_path, engine_type)
```

同理修改 `unload_version` 和 `activate_version` 中的 `model_manager` 调用。

**Step 3: Commit**

```bash
git add app/services/infer_service.py app/services/version_service.py
git commit -m "refactor: 推理和版本服务使用 InferenceEngine 接口"
```

---

## Phase 3: 训练管线扩展（支持 detection 训练）

### Task 15: TrainService 支持 detection 训练

**Files:**
- Modify: `app/services/train_service.py`

**Step 1: 修改 start_training 方法**

在 `app/services/train_service.py` 的 `start_training` 中，修改 `train_config` 构建：

```python
        # 获取模型引擎类型
        engine_type = getattr(model, 'model_type', 'classification') or 'classification'

        # 合并配置
        if engine_type == "detection":
            base_model_name = config.get("model", "yolov8n") if config else "yolov8n"
        else:
            base_model_name = config.get("model", "yolov8n-cls") if config else "yolov8n-cls"

        train_config = {
            "model": base_model_name,
            "model_type": engine_type,
            "epochs": config.get("epochs", settings.default_epochs) if config else settings.default_epochs,
            "batch_size": config.get("batch_size", settings.default_batch_size) if config else settings.default_batch_size,
            "img_size": settings.img_size,
            "batch_ids": batch_ids,
        }
```

**Step 2: 修改 _sync_train 方法**

在 `_sync_train` 中，根据 `model_type` 选择训练方式。检测模型需要 YOLO 格式的标注文件，如果是分类模型则保持现有逻辑不变。在训练调用部分添加分支：

```python
        if config.get("model_type") == "detection":
            # 检测模型训练
            results = model.train(
                data=str(data_dir),
                epochs=config["epochs"],
                imgsz=config["img_size"],
                batch=config["batch_size"],
                project=str(version_dir),
                name="train",
                exist_ok=True,
            )
            model_path = Path(results.save_dir) / "weights" / "best.pt"
            metrics = {
                "mAP50": float(getattr(results, "box.map50", 0) or 0),
                "mAP50-95": float(getattr(results, "box.map", 0) or 0),
            }
        else:
            # 分类模型训练（现有逻辑）
            results = model.train(
                data=str(data_dir),
                epochs=config["epochs"],
                imgsz=config["img_size"],
                batch=config["batch_size"],
                project=str(version_dir),
                name="train",
                exist_ok=True,
            )
            model_path = Path(results.save_dir) / "weights" / "best.pt"
            metrics = {"accuracy": float(getattr(results, "top1", 0) or 0)}
```

**Step 3: Commit**

```bash
git add app/services/train_service.py
git commit -m "feat: TrainService 支持 detection 模型训练"
```

---

## Phase 4: 监控与运维增强

### Task 16: 添加推理指标收集

**Files:**
- Create: `app/middleware/metrics.py`
- Modify: `app/main.py`

**Step 1: 创建指标收集模块**

创建 `app/middleware/metrics.py`：

```python
import time
from collections import deque
from threading import Lock
from dataclasses import dataclass, field


@dataclass
class InferenceMetrics:
    """推理指标收集器"""
    _lock: Lock = field(default_factory=Lock)
    _total_requests: int = 0
    _total_errors: int = 0
    _total_latency_ms: float = 0.0
    _recent_latencies: deque = field(default_factory=lambda: deque(maxlen=1000))

    def record_inference(self, latency_ms: float, success: bool = True):
        with self._lock:
            self._total_requests += 1
            if not success:
                self._total_errors += 1
            self._total_latency_ms += latency_ms
            self._recent_latencies.append(latency_ms)

    def get_metrics(self) -> dict:
        with self._lock:
            recent = list(self._recent_latencies)
            avg_latency = (self._total_latency_ms / self._total_requests) if self._total_requests > 0 else 0
            recent_avg = (sum(recent) / len(recent)) if recent else 0
            p95 = sorted(recent)[int(len(recent) * 0.95)] if len(recent) >= 20 else 0

            return {
                "total_requests": self._total_requests,
                "total_errors": self._total_errors,
                "error_rate": round(self._total_errors / max(self._total_requests, 1) * 100, 2),
                "avg_latency_ms": round(avg_latency, 2),
                "recent_avg_latency_ms": round(recent_avg, 2),
                "p95_latency_ms": round(p95, 2),
            }

    def reset(self):
        with self._lock:
            self._total_requests = 0
            self._total_errors = 0
            self._total_latency_ms = 0.0
            self._recent_latencies.clear()


# 全局指标实例
inference_metrics = InferenceMetrics()
```

**Step 2: 在 InferService 中记录指标**

在 `app/services/infer_service.py` 的 `predict` 方法中，成功和失败时分别调用：

```python
from app.middleware.metrics import inference_metrics
# ... 在推理成功后:
inference_metrics.record_inference(duration, success=True)
# ... 在推理异常后:
inference_metrics.record_inference(duration, success=False)
```

**Step 3: 添加指标查询端点**

在 `app/main.py` 中添加：

```python
@app.get("/api/system/metrics")
async def get_metrics():
    """推理指标"""
    from app.middleware.metrics import inference_metrics
    return inference_metrics.get_metrics()
```

**Step 4: Commit**

```bash
git add app/middleware/metrics.py app/services/infer_service.py app/main.py
git commit -m "feat: 添加推理指标收集和查询端点"
```

---

### Task 17: 增强 GPU 和系统监控端点

**Files:**
- Modify: `app/main.py`

**Step 1: 增强 GPU 状态端点**

修改 `app/main.py` 中的 `gpu_status` 端点，增加显存和使用率：

```python
@app.get("/api/system/gpu")
async def gpu_status():
    """GPU 状态"""
    try:
        import torch
        if not torch.cuda.is_available():
            return {"cuda_available": False}

        total_mem = torch.cuda.get_device_properties(0).total_mem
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
```

**Step 2: 增强系统信息端点**

修改 `system_info` 端点：

```python
@app.get("/api/system/info")
async def system_info():
    """系统信息"""
    import platform
    import psutil

    disk = psutil.disk_usage(str(settings.data_dir))

    return {
        "app_version": "0.3.0",
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "data_dir": str(settings.data_dir),
        "disk_total_gb": round(disk.total / 1024**3, 1),
        "disk_used_gb": round(disk.used / 1024**3, 1),
        "disk_usage_pct": round(disk.percent, 1),
        "loaded_models": len(get_model_manager().list_loaded()),
        "auth_enabled": settings.auth_enabled,
    }
```

注意：如 `psutil` 未安装，改用 `shutil.disk_usage` 或直接去掉磁盘信息。

**Step 3: Commit**

```bash
git add app/main.py
git commit -m "feat: 增强系统监控端点（GPU 显存、磁盘使用）"
```

---

### Task 18: 更新 Docker 配置

**Files:**
- Modify: `docker-compose.yml`

**Step 1: 更新 docker-compose.yml**

```yaml
version: '3.8'

services:
  api:
    build: .
    ports:
      - "8100:10000"
    volumes:
      - ./data:/data
    environment:
      - DATA_DIR=/data
      - DATABASE_URL=sqlite+aiosqlite:///data/metadata.db
      - DEBUG=false
      - API_KEYS=${API_KEYS:-}
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:10000/api/system/health"]
      interval: 30s
      timeout: 10s
      retries: 3
```

**Step 2: Commit**

```bash
git add docker-compose.yml
git commit -m "feat: Docker 配置添加 API_KEYS 环境变量，更新健康检查路径"
```

---

## Phase 5: API 清理与前端适配

### Task 19: 更新推理 API 响应格式

**Files:**
- Modify: `app/api/infer.py`

**Step 1: 修改 predict 端点返回格式**

在 `app/api/infer.py` 的 `predict` 端点中，根据 `model_type` 返回不同格式：

```python
        result = await service.predict(request.model_id, request.image_path)

        duration = (time.time() - start_time) * 1000
        result["total_time_ms"] = round(duration, 2)
        result["mode"] = request.mode

        return result
```

（InferService 已在 Task 14 中按 `model_type` 返回不同结构，此处无需额外改动。）

确保检测模型返回 `detections` 字段而不是 `prediction` 字段即可。这在 Task 14 的 InferService 改造中已处理。

**Step 2: Commit**

```bash
git add app/api/infer.py
git commit -m "refactor: 推理 API 响应区分分类/检测格式"
```

---

### Task 20: 前端 API 适配

**Files:**
- Modify: `frontend/src/api/models.ts`
- Modify: `frontend/src/types/index.ts`

**Step 1: 更新 TypeScript 类型**

在 `frontend/src/types/index.ts` 中更新 Model 相关类型，添加 `model_type`, `classes`, `description` 字段。

**Step 2: 更新 API 调用**

在 `frontend/src/api/models.ts` 中，`createModel` 函数添加新参数支持。

**Step 3: Commit**

```bash
git add frontend/src/api/models.ts frontend/src/types/index.ts
git commit -m "feat: 前端适配模型类型扩展（model_type/classes）"
```

---

### Task 21: 最终验证与集成测试

**Step 1: 启动服务验证**

Run: `cd /Users/junwei/workspace-wujia/smt-aoi-recheck && python -m uvicorn app.main:app --host 0.0.0.0 --port 10000 &`

**Step 2: 测试关键端点**

```bash
# 健康检查（免认证）
curl http://localhost:10000/api/system/health

# 创建分类模型
curl -X POST http://localhost:10000/api/models \
  -H "Content-Type: application/json" \
  -d '{"name": "test-cls", "type": "point", "model_type": "classification", "classes": ["OK", "NG"]}'

# 创建检测模型
curl -X POST http://localhost:10000/api/models \
  -H "Content-Type: application/json" \
  -d '{"name": "test-det", "type": "point", "model_type": "detection", "classes": ["xuhan", "quexi"]}'

# 列出模型
curl http://localhost:10000/api/models

# GPU 状态
curl http://localhost:10000/api/system/gpu

# 系统指标
curl http://localhost:10000/api/system/metrics
```

**Step 3: 测试认证（设置 API Key 后）**

```bash
# 启动时设置 API_KEYS=test-key-123
# 无 key 应返回 401
curl http://localhost:10000/api/models
# 有 key 应正常
curl -H "X-API-Key: test-key-123" http://localhost:10000/api/models
# 健康检查仍免认证
curl http://localhost:10000/api/system/health
```

**Step 4: Commit**

```bash
git add -A
git commit -m "chore: 中间件架构重构完成，验证通过"
```

---

## 实施顺序总结

| Task | Phase | 描述 | 依赖 |
|------|-------|------|------|
| 1 | P1 | 扩展配置项 | - |
| 2 | P1 | API Key 认证中间件 | Task 1 |
| 3 | P1 | 统一错误处理器 | - |
| 4 | P1 | 注册中间件到 main.py | Task 2, 3 |
| 5 | P1 | SQLite WAL + 数据迁移 | - |
| 6 | P2 | Model 表扩展 | Task 5 |
| 7 | P2 | Schema 扩展 | Task 6 |
| 8 | P2 | InferenceEngine 基类 | - |
| 9 | P2 | YOLOClassifier 实现接口 | Task 8 |
| 10 | P2 | ModelManager 多引擎 | Task 9, 11 |
| 11 | P2 | YOLODetector 检测引擎 | Task 8 |
| 12 | P2 | ModelService 扩展 | Task 6 |
| 13 | P2 | 模型 API 端点更新 | Task 7, 12 |
| 14 | P2 | InferService/VersionService 改造 | Task 10 |
| 15 | P3 | TrainService detection 支持 | Task 14 |
| 16 | P4 | 推理指标收集 | Task 14 |
| 17 | P4 | GPU/系统监控增强 | - |
| 18 | P4 | Docker 配置更新 | Task 4 |
| 19 | P5 | 推理 API 响应格式 | Task 14 |
| 20 | P5 | 前端 API 适配 | Task 13 |
| 21 | P5 | 集成测试验证 | All |

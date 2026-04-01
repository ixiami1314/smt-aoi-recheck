# SMT AOI AI 复检系统 — 中间件架构重构设计

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**日期**: 2026-04-01
**目标**: 将现有系统重构为中间件，对上层 MES/产线管理系统提供模型生成、训练和推理服务
**策略**: 基于现有代码服务化重构（方案 B）
**状态**: 设计已批准

---

## 1. 需求背景

### 1.1 业务定位
系统作为中间件，对上层 MES/产线管理系统提供 AI 模型服务：
- 模型生命周期管理（创建、训练、版本管理、部署）
- 推理服务（分类 + 目标检测）
- 系统监控与健康检查

### 1.2 需求总结

| 维度 | 需求 |
|------|------|
| 调用方 | MES/产线管理系统 |
| 租户 | 单租户 |
| 推理能力 | 分类 + 目标检测 |
| 集成方式 | REST API 同步调用 |
| 改造策略 | 基于现有代码重构 |
| 性能要求 | 中等（<20ms, 10-50 QPS） |

---

## 2. 整体架构

```
┌─────────────────────────────────────────────────────────┐
│                    MES / 产线系统                        │
└──────────────────────┬──────────────────────────────────┘
                       │ REST API (API Key 认证)
┌──────────────────────▼──────────────────────────────────┐
│                  中间件 API 层                            │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐   │
│  │ 模型管理  │ │ 训练管理  │ │ 推理服务  │ │ 系统监控  │   │
│  │  API     │ │  API     │ │  API     │ │  API     │   │
│  └────┬─────┘ └────┬─────┘ └────┬─────┘ └────┬─────┘   │
├───────┴────────────┴────────────┴────────────┴──────────┤
│                   服务层                                  │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐   │
│  │ModelService│ │TrainService│ │InferService│ │MonitorSvc│  │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘   │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐                │
│  │VersionSvc│ │PrototypeSvc│ │SimService│                │
│  └──────────┘ └──────────┘ └──────────┘                │
├─────────────────────────────────────────────────────────┤
│                   核心引擎层                              │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐    │
│  │YOLO Classifier│ │Feature Extractor│ │ModelManager │    │
│  │(分类)         │ │(特征提取)       │ │(LRU缓存)    │    │
│  └──────────────┘ └──────────────┘ └──────────────┘    │
│  ┌──────────────┐                                       │
│  │YOLO Detector  │  ← 新增：目标检测引擎                 │
│  └──────────────┘                                       │
├─────────────────────────────────────────────────────────┤
│                   存储层                                  │
│  ┌──────────┐ ┌──────────┐ ┌──────────────────────┐    │
│  │ SQLite   │ │ 文件系统  │ │ 模型仓库（版本化）    │    │
│  │(WAL模式) │ │          │ │                      │    │
│  └──────────┘ └──────────┘ └──────────────────────┘    │
└─────────────────────────────────────────────────────────┘
```

### 关键设计决策

1. **保留三层架构**（API → Service → Core），沿用现有分层
2. **模型类型扩展**：`model_type` 支持 `classification` 和 `detection`
3. **SQLite WAL 模式**：满足中等性能要求
4. **推理引擎统一接口**：分类和检测共享 ModelManager 和热切换

---

## 3. API 设计

### 3.1 认证

- **方式**：API Key（Header: `X-API-Key`）
- **管理**：环境变量 `API_KEYS=key1,key2,key3`
- **排除**：`GET /api/system/health` 免认证

### 3.2 模型管理

```
POST   /api/models                    # 创建模型
GET    /api/models                    # 列出模型
GET    /api/models/{id}               # 模型详情
DELETE /api/models/{id}               # 删除模型
```

**创建分类模型：**
```json
{
  "name": "P080-焊点检测",
  "type": "point",
  "model_type": "classification",
  "classes": ["OK", "NG"],
  "description": "P080点位焊点OK/NG分类"
}
```

**创建检测模型：**
```json
{
  "name": "P080-缺陷定位",
  "type": "point",
  "model_type": "detection",
  "classes": ["xuhan", "quexi", "pianyi"],
  "description": "P080点位缺陷检测定位"
}
```

### 3.3 数据管理

```
POST   /api/images/import             # 批量导入
GET    /api/images?model_id=&label=&skip=&limit=
PATCH  /api/images/{id}               # 更新标签
DELETE /api/images/{id}               # 删除
GET    /api/images/stats?model_id=    # 统计
```

### 3.4 训练管理

```
POST   /api/train/start               # 启动训练
GET    /api/train/status/{task_id}    # 训练状态
POST   /api/train/stop/{task_id}      # 停止训练
```

请求：
```json
{
  "model_id": 1,
  "batch_ids": ["batch-20260327"],
  "epochs": 50,
  "batch_size": 32
}
```

### 3.5 版本管理

```
GET    /api/versions?model_id=        # 版本列表
POST   /api/versions/{id}/load        # 加载到GPU
POST   /api/versions/{id}/activate    # 激活（原子切换）
POST   /api/versions/{id}/unload      # 卸载
DELETE /api/versions/{id}             # 删除
```

### 3.6 推理

```
POST   /api/infer/predict             # 单张推理（同步）
POST   /api/infer/batch               # 批量推理
GET    /api/infer/status/{model_id}   # 推理服务状态
```

**分类推理响应：**
```json
{
  "model_id": 1,
  "version": 2,
  "prediction": "OK",
  "confidence": 0.95,
  "probabilities": {"OK": 0.95, "NG": 0.05},
  "inference_time_ms": 12.5
}
```

**检测推理响应：**
```json
{
  "model_id": 2,
  "version": 1,
  "detections": [
    {
      "class": "xuhan",
      "confidence": 0.88,
      "bbox": [100, 50, 200, 150]
    }
  ],
  "inference_time_ms": 15.0
}
```

### 3.7 系统监控

```
GET    /api/system/health             # 健康检查（免认证）
GET    /api/system/gpu                # GPU 状态
GET    /api/system/info               # 系统信息
GET    /api/system/metrics            # 推理指标
```

### 3.8 错误处理标准化

```json
{
  "error": {
    "code": "MODEL_NOT_FOUND",
    "message": "模型 ID 999 不存在",
    "detail": null
  }
}
```

错误码：
| 错误码 | HTTP 状态码 | 含义 |
|--------|-----------|------|
| `UNAUTHORIZED` | 401 | API Key 无效 |
| `MODEL_NOT_FOUND` | 404 | 模型不存在 |
| `NO_ACTIVE_VERSION` | 400 | 无激活版本 |
| `VERSION_NOT_LOADED` | 400 | 版本未加载 |
| `TRAINING_IN_PROGRESS` | 409 | 训练任务进行中 |
| `INSUFFICIENT_DATA` | 400 | 训练数据不足 |
| `INTERNAL_ERROR` | 500 | 服务器内部错误 |

---

## 4. 数据模型

### 4.1 Model 表（扩展）

```python
class Model:
    id: int
    name: str                       # "P080-焊点检测"
    type: str                       # "point" | "part"
    model_type: str                 # "classification" | "detection"
    classes: str (JSON)             # ["OK", "NG"] 或 ["xuhan", ...]
    description: str | None
    active_version_id: int | None
    created_at: datetime
    updated_at: datetime
```

### 4.2 ModelVersion 表（不变）

```python
class ModelVersion:
    id: int
    model_id: int
    version: int
    status: str                     # training | completed | failed
    file_path: str
    metrics: str (JSON)
    is_loaded: bool
    trained_at: datetime
```

### 4.3 ImageRecordNew 表（不变）

```python
class ImageRecordNew:
    id: int
    model_id: int
    file_path: str
    label: str
    batch_id: str
    feature_vector: str | None
    is_deleted: bool
    created_at: datetime
```

### 4.4 TrainingTaskNew 表（不变）

```python
class TrainingTaskNew:
    id: int
    model_id: int
    target_version: int
    batch_ids: str (JSON)
    status: str                     # pending | running | completed | failed
    progress: int
    error_message: str | None
    config: str (JSON)
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
```

### 4.5 文件存储结构

```
/data/
├── base-models/                        # 基础预训练模型
│   ├── yolov8n-cls.pt
│   └── yolov8n.pt                      # 检测基础模型
├── models/                             # 训练产物
│   ├── {model_id}/
│   │   ├── v1/
│   │   │   ├── model.pt
│   │   │   └── config.json
│   │   └── v2/
│   │       └── ...
└── metadata.db                         # SQLite (WAL)
```

---

## 5. 核心引擎改造

### 5.1 推理引擎统一接口

```python
from abc import ABC, abstractmethod

class InferenceEngine(ABC):
    """推理引擎基类"""

    @abstractmethod
    async def predict(self, image_path: str) -> dict:
        """单张推理"""

    @abstractmethod
    async def predict_batch(self, image_paths: list[str]) -> list[dict]:
        """批量推理"""

    @abstractmethod
    def load_model(self, model_path: str) -> None:
        """加载模型到内存"""

    @abstractmethod
    def unload_model(self) -> None:
        """释放模型"""
```

### 5.2 ClassificationEngine

基于现有 `YOLOClassifier` 封装，实现 `InferenceEngine` 接口。

### 5.3 DetectionEngine（新增）

基于 YOLO detection 模型封装，实现 `InferenceEngine` 接口。

### 5.4 ModelManager 改造

```python
class ModelManager:
    """统一的模型缓存管理，根据 model_type 创建对应引擎"""

    def __init__(self, max_models: int = 3):
        self._cache: OrderedDict[int, InferenceEngine] = {}
        self._max_models = max_models

    def get_engine(self, version_id: int, model_type: str) -> InferenceEngine
    def load(self, version_id: int, model_path: str, model_type: str)
    def unload(self, version_id: int)
```

### 5.5 TrainService 改造

```python
class TrainService:
    async def start_training(self, model_id: int, config: dict):
        model = await self._get_model(model_id)
        if model.model_type == "classification":
            return await self._train_classification(model, config)
        elif model.model_type == "detection":
            return await self._train_detection(model, config)
```

### 5.6 配置扩展

```python
class Settings(BaseSettings):
    # 现有配置保留
    data_dir: str
    db_url: str

    # 新增
    api_keys: list[str] = []
    max_detection_models: int = 2
    base_detection_model: str = "yolov8n.pt"
    cors_origins: list[str] = ["*"]
```

---

## 6. 认证中间件

```python
# middleware/auth.py
async def api_key_auth(request: Request, call_next):
    if request.url.path == "/api/system/health":
        return await call_next(request)

    api_key = request.headers.get("X-API-Key")
    if api_key not in settings.api_keys:
        return JSONResponse(status_code=401, content={
            "error": {"code": "UNAUTHORIZED", "message": "无效的 API Key"}
        })

    return await call_next(request)
```

---

## 7. 改造路径

### Phase 1：基础设施（API 认证 + 错误处理标准化）
- 新增 API Key 认证中间件
- 统一错误响应格式
- SQLite WAL 模式启用
- 涉及文件：`config.py`, `main.py`, 新增 `middleware/auth.py`
- 复杂度：低

### Phase 2：模型类型扩展（支持 detection）
- Model 表增加 `model_type`, `classes`, `description`, `updated_at` 字段
- 数据库迁移脚本
- InferenceEngine 基类 + DetectionEngine 实现
- ModelManager 改造支持多引擎
- 涉及文件：`db_models.py`, `classifier.py`, 新增 `detector.py`
- 复杂度：中

### Phase 3：训练管线扩展
- TrainService 支持 detection 训练
- 检测模型的数据增强管道（bbox 变换）
- 检测模型评估指标（mAP）
- 涉及文件：`train_service.py`, `augmentations.py`
- 复杂度：中

### Phase 4：监控与运维增强
- 推理指标收集（延迟、QPS、错误率）
- 健康检查增强（DB 连通性、模型加载状态）
- Docker compose 更新
- 涉及文件：`main.py`, 新增 `middleware/metrics.py`
- 复杂度：低

### Phase 5：API 清理与文档
- 移除旧版 v1 API
- OpenAPI 文档完善
- MES 集成指南
- 涉及文件：各 API 模块
- 复杂度：低

---

## 8. 与现有系统的变更总结

### 新增
- API Key 认证中间件
- `model_type`, `classes`, `description` 模型字段
- `InferenceEngine` 基类和 `DetectionEngine`
- `base_detection_model` 检测基础模型
- 推理指标收集
- 统一错误格式

### 修改
- Model 表结构扩展
- ModelManager 支持多引擎
- TrainService 支持检测训练
- 配置增加 api_keys 等
- SQLite 启用 WAL 模式
- 推理 API 响应格式（区分分类/检测）

### 移除
- 旧版 v1 API（统一到一套 API）

### 保留
- 三层架构（API → Service → Core）
- 版本管理和热切换机制
- 相似度分析
- 原型训练
- 自动分类
- 前端管理控制台

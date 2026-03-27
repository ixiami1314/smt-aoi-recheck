# SMT AOI 复检系统重构 - 松耦合设计

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 重构系统为松耦合架构，去掉图片名称解析逻辑，支持模型版本管理和热切换部署

**Architecture:** 模型（Model）成为核心实体，显式创建和管理。图片由调用者提供标签，支持版本化和热切换推理。

**Tech Stack:** FastAPI, SQLAlchemy async, YOLOv8-classification, SQLite

---

## 核心实体设计

### Model（模型）
```python
class Model:
    id: int
    name: str              # 如 "P080", "料号-001"
    type: str              # "point" | "part"
    active_version_id: int | None  # 当前激活版本
    created_at: datetime
```

### ModelVersion（模型版本）
```python
class ModelVersion:
    id: int
    model_id: int
    version: int           # 1, 2, 3...
    status: str            # "training" | "completed" | "failed"
    file_path: str         # 模型文件路径
    metrics: dict          # {"accuracy": 0.95, ...}
    is_loaded: bool        # 是否在GPU内存中
    trained_at: datetime
```

### Image（图片）
```python
class Image:
    id: int
    model_id: int
    file_path: str         # 图片绝对路径
    label: str             # "OK" | "NG" | "NA"
    batch_id: str          # 批次标识，如 "batch-20260327"
    feature_vector: bytes | None  # 相似度特征向量（可选）
    created_at: datetime
```

### TrainingTask（训练任务）
```python
class TrainingTask:
    id: int
    model_id: int
    target_version: int    # 训练完成后生成的版本号
    batch_ids: list[str]   # 训练用的批次列表
    status: str            # "pending" | "running" | "completed" | "failed"
    progress: int          # 0-100
    error_message: str | None
    config: dict           # {"epochs": 50, "batch_size": 32, ...}
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
```

---

## 标签定义

| 标签 | 含义 |
|------|------|
| OK | 确认正常（假NG） |
| NG | 确认缺陷（真NG） |
| NA | 待定/未标注 |

---

## 核心 API 设计

### 1. 模型管理
```
POST   /api/models                     # 创建模型
GET    /api/models                     # 列出所有模型
GET    /api/models/{model_id}          # 获取模型详情
DELETE /api/models/{model_id}          # 删除模型（需无激活版本）
```

**创建模型请求：**
```json
{
  "name": "P080",
  "type": "point"
}
```

### 2. 数据导入
```
POST   /api/images/import              # 批量导入图片
GET    /api/images                     # 查询图片列表（支持按model_id, label, batch_id筛选）
DELETE /api/images/{image_id}          # 删除图片
```

**批量导入请求：**
```json
{
  "model_id": 1,
  "batch_id": "batch-20260327",
  "images": [
    {"path": "/data/images/img1.jpg", "label": "OK"},
    {"path": "/data/images/img2.jpg", "label": "NG"},
    {"path": "/data/images/img3.jpg", "label": "NA"}
  ]
}
```

### 3. 训练管理
```
POST   /api/train/start                # 启动训练
GET    /api/train/status/{task_id}     # 查询训练状态
POST   /api/train/stop/{task_id}       # 停止训练
GET    /api/train/tasks                # 列出训练任务
```

**启动训练请求：**
```json
{
  "model_id": 1,
  "batch_ids": ["batch-20260327", "batch-20260328"],
  "epochs": 50,
  "batch_size": 32
}
```

### 4. 版本管理
```
POST   /api/versions/{version_id}/load      # 加载版本到GPU
POST   /api/versions/{version_id}/activate  # 激活版本（设为推理用版本）
POST   /api/versions/{version_id}/unload    # 卸载版本释放显存
GET    /api/models/{model_id}/versions      # 列出模型所有版本
DELETE /api/versions/{version_id}           # 删除版本
```

### 5. 推理
```
POST   /api/infer/predict              # 单张推理
POST   /api/infer/batch                # 批量推理
GET    /api/infer/status/{model_id}    # 查询模型推理状态（激活版本、加载状态）
```

**推理请求：**
```json
{
  "model_id": 1,
  "image_path": "/data/test/sample.jpg"
}
```

**推理响应：**
```json
{
  "model_id": 1,
  "version": 2,
  "image": "sample.jpg",
  "prediction": "OK",
  "confidence": 0.95,
  "probabilities": {"OK": 0.95, "NG": 0.05},
  "inference_time_ms": 12.5
}
```

### 6. 相似度（保留）
```
POST   /api/similarity/extract         # 提取特征（按model_id）
POST   /api/similarity/search          # 相似图片搜索
POST   /api/similarity/compare         # 比较两张图片相似度
```

---

## 标准工作流程

```
1. 创建模型
   POST /api/models {"name": "P080", "type": "point"}
   → {"model_id": 1, "name": "P080", "type": "point"}

2. 导入数据（可多次）
   POST /api/images/import {
     "model_id": 1,
     "batch_id": "batch-20260327",
     "images": [
       {"path": "/data/img1.jpg", "label": "OK"},
       {"path": "/data/img2.jpg", "label": "NG"}
     ]
   }
   → {"imported": 2, "skipped": 0}

3. 启动训练
   POST /api/train/start {
     "model_id": 1,
     "batch_ids": ["batch-20260327"]
   }
   → {"task_id": "xxx", "target_version": 1}

4. 等待训练完成
   GET /api/train/status/xxx
   → {"status": "completed", "version": 1}

5. 热切换部署
   POST /api/versions/1/load      # 加载 v1 到 GPU
   POST /api/versions/1/activate  # 激活 v1（原子切换）

6. 推理
   POST /api/infer/predict {
     "model_id": 1,
     "image_path": "/data/test.jpg"
   }
   → 使用激活的 v1 版本推理

7. 版本更新（热切换）
   POST /api/train/start {...}    # 训练生成 v2
   POST /api/versions/2/load      # 加载 v2
   POST /api/versions/2/activate  # 切换到 v2（原子操作）
   POST /api/versions/1/unload    # 卸载 v1 释放显存
```

---

## 关键规则

1. **推理必须指定模型ID**：`model_id` 必传，系统自动使用该模型的激活版本
2. **无激活版本则推理不可用**：返回错误，提示需要先激活版本
3. **同一模型串行训练**：同时只能有一个训练任务
4. **热切换保证**：先加载新版本，再激活，最后卸载旧版本
5. **版本不自动清理**：保留所有版本，需手动删除

---

## 与现有系统的变更

### 需要移除
- `app/services/metadata_parser.py` - 文件名解析器
- `ImageMeta` 中的字段：station, point, defect_type, part_no, board_no, side, version
- `DefectType` 枚举
- `group_type` + `group_id` 组合标识方式

### 需要新增
- `Model` 表和 `ModelService`
- `ModelVersion` 表和版本管理逻辑
- `TrainingTask` 表
- 版本 load/activate/unload API
- 热切换推理逻辑

### 需要修改
- `Image` 表结构简化
- 训练逻辑改为基于 model_id + batch_ids
- 推理逻辑改为基于 model_id 自动查找激活版本
- 所有 API 请求/响应结构调整

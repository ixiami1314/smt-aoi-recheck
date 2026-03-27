# SMT AOI 复检系统 API 文档（v2）

> 新版松耦合架构 API，推荐使用

## 概述

v2 API 采用松耦合设计：
- **模型**（Model）是核心实体，显式创建和管理
- **版本**（Version）管理模型的不同版本
- **图片**（Image）由调用者提供标签（OK/NG/NA）
- **热切换**：先加载新版本，再激活，最后卸载旧版本

## 基础 URL

```
http://localhost:10000/api/v2
```

## 模型管理

### 创建模型

```http
POST /api/v2/models
Content-Type: application/json

{
  "name": "P080",
  "type": "point"
}
```

**type 可选值**: `point`（点位）或 `part`（料号）

**响应**:
```json
{
  "id": 1,
  "name": "P080",
  "type": "point",
  "active_version_id": null,
  "created_at": "2026-03-27T00:00:00"
}
```

### 列出模型

```http
GET /api/v2/models
```

### 获取模型详情

```http
GET /api/v2/models/{model_id}
```

### 删除模型

```http
DELETE /api/v2/models/{model_id}
```

## 数据导入

### 批量导入图片

```http
POST /api/v2/images/import
Content-Type: application/json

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

**label 可选值**: `OK`（正常）、`NG`（缺陷）、`NA`（待定）

**响应**:
```json
{
  "imported": 3,
  "skipped": 0,
  "errors": [],
  "duration_ms": 125.5
}
```

### 查询图片列表

```http
GET /api/v2/images?model_id=1&label=OK&batch_id=batch-20260327&skip=0&limit=100
```

### 更新图片标签

```http
PATCH /api/v2/images/{image_id}
Content-Type: application/json

{
  "label": "OK"
}
```

### 删除图片

```http
DELETE /api/v2/images/{image_id}
```

## 训练管理

### 启动训练

```http
POST /api/v2/train/start
Content-Type: application/json

{
  "model_id": 1,
  "batch_ids": ["batch-20260327", "batch-20260328"],
  "epochs": 50,
  "batch_size": 32
}
```

**响应**:
```json
{
  "task_id": "abc12345",
  "message": "训练任务已启动"
}
```

### 查询训练状态

```http
GET /api/v2/train/status/{task_id}
```

### 停止训练

```http
POST /api/v2/train/stop/{task_id}
```

## 版本管理

### 列出版本

```http
GET /api/v2/versions?model_id=1
```

### 加载版本到GPU

```http
POST /api/v2/versions/{version_id}/load
```

### 激活版本（原子切换）

```http
POST /api/v2/versions/{version_id}/activate
```

**前提**: 版本必须已加载（is_loaded = true）

### 卸载版本

```http
POST /api/v2/versions/{version_id}/unload
```

### 删除版本

```http
DELETE /api/v2/versions/{version_id}
```

**前提**: 版本不能是激活版本

## 推理

### 单张图片推理

```http
POST /api/v2/infer/predict
Content-Type: application/json

{
  "model_id": 1,
  "image_path": "/data/test/sample.jpg"
}
```

**响应**:
```json
{
  "model_id": 1,
  "model_name": "P080",
  "version": 2,
  "prediction": "OK",
  "confidence": 0.95,
  "probabilities": {"OK": 0.95, "NG": 0.05},
  "inference_time_ms": 12.5,
  "total_time_ms": 15.2
}
```

**错误情况**:
- 模型无激活版本：`{"detail": "模型无激活版本，请先激活一个版本"}`
- 版本未加载：`{"detail": "版本未加载，请先加载版本"}`

### 批量推理

```http
POST /api/v2/infer/batch
Content-Type: application/json

{
  "model_id": 1,
  "image_paths": [
    "/data/test/img1.jpg",
    "/data/test/img2.jpg"
  ]
}
```

### 获取推理状态

```http
GET /api/v2/infer/status/{model_id}
```

**响应**:
```json
{
  "model_id": 1,
  "model_name": "P080",
  "model_type": "point",
  "active_version": {
    "id": 2,
    "version": 2,
    "status": "completed",
    "is_loaded": true
  },
  "available_versions": 3,
  "loaded_versions": 1
}
```

## 相似度分析

### 提取特征

```http
POST /api/v2/similarity/extract
Content-Type: application/json

{
  "model_id": 1
}
```

### 搜索相似图片

```http
POST /api/v2/similarity/search
Content-Type: application/json

{
  "image_id": 123,
  "top_k": 10
}
```

### 比较两张图片

```http
POST /api/v2/similarity/compare
Content-Type: application/json

{
  "image_id_1": 123,
  "image_id_2": 456
}
```

## 标准工作流程

### 1. 创建模型

```bash
curl -X POST http://localhost:10000/api/v2/models \
  -H "Content-Type: application/json" \
  -d '{"name": "P080", "type": "point"}'
```

### 2. 导入数据（可多次）

```bash
curl -X POST http://localhost:10000/api/v2/images/import \
  -H "Content-Type: application/json" \
  -d '{
    "model_id": 1,
    "batch_id": "batch-20260327",
    "images": [
      {"path": "/data/img1.jpg", "label": "OK"},
      {"path": "/data/img2.jpg", "label": "NG"}
    ]
  }'
```

### 3. 启动训练

```bash
curl -X POST http://localhost:10000/api/v2/train/start \
  -H "Content-Type: application/json" \
  -d '{
    "model_id": 1,
    "batch_ids": ["batch-20260327"]
  }'
```

### 4. 查询训练状态

```bash
curl http://localhost:10000/api/v2/train/status/{task_id}
```

### 5. 热切换部署

```bash
# 加载新版本
curl -X POST http://localhost:10000/api/v2/versions/1/load

# 激活（原子切换）
curl -X POST http://localhost:10000/api/v2/versions/1/activate

# 卸载旧版本（可选）
curl -X POST http://localhost:10000/api/v2/versions/0/unload
```

### 6. 推理

```bash
curl -X POST http://localhost:10000/api/v2/infer/predict \
  -H "Content-Type: application/json" \
  -d '{"model_id": 1, "image_path": "/data/test.jpg"}'
```

### 7. 版本更新（热切换）

```bash
# 训练生成 v2
curl -X POST http://localhost:10000/api/v2/train/start ...

# 加载 v2
curl -X POST http://localhost:10000/api/v2/versions/2/load

# 切换到 v2（原子操作）
curl -X POST http://localhost:10000/api/v2/versions/2/activate

# 卸载 v1 释放显存
curl -X POST http://localhost:10000/api/v2/versions/1/unload
```

## 关键规则

1. **推理必须指定模型ID**：`model_id` 必传
2. **无激活版本则推理不可用**：返回错误
3. **同一模型串行训练**：同时只能有一个训练任务
4. **热切换保证**：先加载 -> 再激活 -> 最后卸载
5. **版本不自动清理**：保留所有版本，需手动删除

## 错误处理

| 状态码 | 含义 | 示例 |
|--------|------|------|
| 400 | 请求错误 | 模型名称已存在 |
| 404 | 资源不存在 | 模型不存在 |
| 409 | 状态冲突 | 模型已有训练任务进行中 |

# SMT AOI AI复检系统

基于YOLO的SMT产线AOI图片AI复检系统。

## 功能特性

- **数据管理**: 扫描、解析、分类NG图片
- **相似度分析**: 特征提取、相似度评分、聚类、异常检测
- **模型训练**: 按点位/料号训练分类模型，自动处理类别不平衡
- **模型推理**: 单张/批量推理，模型热加载

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 启动服务

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Docker部署

```bash
docker-compose up -d
```

## API文档

启动后访问: http://localhost:8000/docs

## 目录结构

```
smt-aoi-recheck/
├── app/
│   ├── api/                  # API路由
│   │   ├── data.py          # 数据管理API
│   │   ├── similarity.py    # 相似度API
│   │   ├── train.py         # 训练API
│   │   └── infer.py         # 推理API
│   ├── core/                 # 核心模块
│   │   ├── feature_extractor.py  # 特征提取
│   │   ├── classifier.py    # YOLO分类器
│   │   └── augmentations.py # 数据增强
│   ├── models/               # 数据模型
│   │   ├── schemas.py       # Pydantic模型
│   │   ├── database.py      # 数据库配置
│   │   └── db_models.py     # ORM模型
│   ├── services/             # 业务服务
│   │   ├── data_service.py
│   │   ├── similarity_service.py
│   │   ├── train_service.py
│   │   └── infer_service.py
│   ├── utils/                # 工具函数
│   │   ├── parser.py        # 文件名解析
│   │   └── logger.py        # 日志
│   ├── config.py            # 配置
│   └── main.py              # 入口
├── data/                     # 数据目录（挂载）
│   ├── by_point/            # 按点位组织
│   │   └── P080/
│   │       ├── train/       # 训练数据
│   │       │   └── 2024-03-26_batch001/
│   │       │       ├── OK/
│   │       │       └── NG/
│   │       └── models/      # 模型文件
│   │           └── 0.0.1/
│   ├── by_part/             # 按料号组织
│   └── metadata.db          # 元数据库
├── tests/                    # 测试
├── docs/                     # 文档
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

## 文件名格式

```
S00051_P080_XH_OK_L87_051-005458-00-TOP-V01.jpg
```

| 字段 | 说明 |
|------|------|
| S00051 | 机台编号 |
| P080 | 点位编号 |
| XH | 缺陷类型编码 |
| OK | 人工复检结果 (OK/NG) |
| L87 | 料号 |
| 051-005458-00 | 板号 |
| TOP | 板面 (TOP/BOT) |
| V01 | 版本号 |

## 缺陷类型编码

| 编码 | 含义 |
|------|------|
| XH | 虚焊 |
| QS | 缺锡 |
| LT | 连锡 |
| QJ | 缺件 |
| PY | 偏移 |

## API端点

### 数据管理
- `POST /api/data/scan` - 扫描目录
- `GET /api/data/images` - 查询图片列表
- `GET /api/data/stats/{group_type}/{group_id}` - 获取统计
- `DELETE /api/data/images/{id}` - 删除记录

### 相似度
- `POST /api/similarity/extract` - 提取特征
- `POST /api/similarity/batch` - 批量提取
- `POST /api/similarity/compare` - 比较相似度
- `POST /api/similarity/search` - 相似检索
- `GET /api/similarity/clusters/{group_type}/{group_id}` - 聚类
- `POST /api/similarity/outliers` - 异常检测

### 训练
- `POST /api/train/start` - 启动训练
- `GET /api/train/status/{task_id}` - 查询状态
- `GET /api/train/logs/{task_id}` - 获取日志
- `POST /api/train/stop/{task_id}` - 停止训练
- `GET /api/train/metrics/{task_id}` - 获取指标

### 推理
- `POST /api/infer/predict` - 单张推理
- `POST /api/infer/batch` - 批量推理
- `GET /api/infer/models` - 列出模型
- `POST /api/infer/models/load` - 加载模型
- `POST /api/infer/models/unload` - 卸载模型

## 使用示例

### 1. 扫描数据

```bash
curl -X POST http://localhost:8000/api/data/scan \
  -H "Content-Type: application/json" \
  -d '{"group_type": "point", "directory": "/data/by_point/P080"}'
```

### 2. 训练模型

```bash
curl -X POST http://localhost:8000/api/train/start \
  -H "Content-Type: application/json" \
  -d '{
    "group_type": "point",
    "group_id": "P080",
    "train_batches": ["2024-03-26_batch001"],
    "epochs": 50
  }'
```

### 3. 推理预测

```bash
curl -X POST http://localhost:8000/api/infer/predict \
  -H "Content-Type: application/json" \
  -d '{
    "image_path": "/data/by_point/P080/train/2024-03-26_batch001/OK/test.jpg",
    "group_type": "point",
    "group_id": "P080"
  }'
```

## 开发

### 运行测试

```bash
pytest tests/ -v
```

### 代码风格

使用 Python 3.10+ 特性，遵循 PEP 8 规范。

## v2 API（推荐）

v2 API 采用松耦合架构，推荐用于新项目。

### 主要特性

- **模型管理**：显式创建和管理模型实体
- **版本控制**：支持多版本并存，可热切换
- **标签导入**：图片标签由调用者提供（OK/NG/NA）
- **原子切换**：先加载新版本，再激活，零停机部署

### 快速示例

```bash
# 创建模型
curl -X POST http://localhost:10000/api/v2/models \
  -H "Content-Type: application/json" \
  -d '{"name": "P080", "type": "point"}'

# 导入数据
curl -X POST http://localhost:10000/api/v2/images/import \
  -H "Content-Type: application/json" \
  -d '{
    "model_id": 1,
    "batch_id": "batch-001",
    "images": [
      {"path": "/data/img1.jpg", "label": "OK"},
      {"path": "/data/img2.jpg", "label": "NG"}
    ]
  }'

# 训练
curl -X POST http://localhost:10000/api/v2/train/start \
  -H "Content-Type: application/json" \
  -d '{"model_id": 1, "batch_ids": ["batch-001"]}'

# 热切换部署
curl -X POST http://localhost:10000/api/v2/versions/1/load
curl -X POST http://localhost:10000/api/v2/versions/1/activate

# 推理
curl -X POST http://localhost:10000/api/v2/infer/predict \
  -H "Content-Type: application/json" \
  -d '{"model_id": 1, "image_path": "/data/test.jpg"}'
```

### v2 API 文档

详细文档请参阅 [docs/api-v2.md](docs/api-v2.md)

## License

MIT

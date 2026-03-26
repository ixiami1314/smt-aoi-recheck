# SMT AOI AI复检系统设计文档

## 1. 项目概述

### 1.1 业务目标
为SMT生产线上的AOI设备输出的NG图片进行AI复检，判断AOI判定的NG是真NG还是假NG（误报）。

### 1.2 核心需求
- 按点位或料号训练独立的分类模型
- 支持数据分类、相似度评分、模型训练、推理等完整API服务
- 处理严重的类别不平衡问题（OK:NG = 99:1）

### 1.3 技术选型
- **后端框架**: Python + FastAPI
- **基础模型**: YOLOv8-classification
- **特征提取**: ResNet50（预训练）
- **数据库**: SQLite
- **部署环境**: 本地服务器（GPU: RTX 3090 @ office-242）

---

## 2. 数据规格

### 2.1 文件名格式
```
S00051_P080_XH_OK_L87_051-005458-00-TOP-V01.jpg
```

| 字段位置 | 字段名 | 示例值 | 说明 |
|---------|--------|--------|------|
| 0 | station | S00051 | 机台/站点编号 |
| 1 | point | P080 | 点位编号 |
| 2 | defect_type | XH | 缺陷类型编码 |
| 3 | label | OK | 人工复检结果（OK/NG） |
| 4 | part_no | L87 | 料号 |
| 5 | board_no | 051-005458-00 | 板号 |
| 6 | side | TOP | 板面（TOP/BOT） |
| 7 | version | V01 | 版本号 |

### 2.2 缺陷类型编码
| 编码 | 含义 |
|------|------|
| XH | 虚焊 |
| QS | 缺锡 |
| LT | 连锡 |
| QJ | 缺件 |
| PY | 偏移 |

### 2.3 目录结构
```
/data/
├── by_point/                          # 按点位组织
│   ├── P080/
│   │   ├── train/
│   │   │   ├── 2024-03-26_batch001/
│   │   │   │   ├── OK/
│   │   │   │   └── NG/
│   │   │   └── 2024-03-27_batch002/
│   │   └── models/
│   │       └── 0.0.1/
│   │           ├── model.pt
│   │           └── config.json
│   └── P081/
├── by_part/                           # 按料号组织
│   └── L87/
│       ├── train/
│       └── models/
└── metadata.db                        # SQLite元数据库
```

### 2.4 数据规模
- 每个点位：50-200张图片
- 类别比例：OK:NG ≈ 99:1

---

## 3. 系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                      SMT AOI AI复检系统                          │
├─────────────────────────────────────────────────────────────────┤
│  API Layer (FastAPI)                                            │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐           │
│  │ 数据管理  │ │ 相似度   │ │ 模型训练 │ │ 模型推理 │           │
│  │  API     │ │  API     │ │  API     │ │  API     │           │
│  └────┬─────┘ └────┬─────┘ └────┬─────┘ └────┬─────┘           │
├───────┴────────────┴────────────┴────────────┴──────────────────┤
│  Service Layer                                                  │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐           │
│  │DataService│ │SimService│ │TrainSvc │ │InferSvc │           │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘           │
├─────────────────────────────────────────────────────────────────┤
│  Core Layer                                                     │
│  ┌──────────────────┐  ┌──────────────────┐                    │
│  │ YOLO Classifier  │  │ Similarity Engine │                    │
│  └──────────────────┘  └──────────────────┘                    │
├─────────────────────────────────────────────────────────────────┤
│  Storage Layer                                                  │
│  ┌──────────┐ ┌──────────┐ ┌──────────────────────┐            │
│  │ 文件系统  │ │ SQLite   │ │ 模型仓库            │            │
│  └──────────┘ └──────────┘ └──────────────────────┘            │
└─────────────────────────────────────────────────────────────────┘
```

---

## 4. 模块设计

### 4.1 数据管理模块

#### API端点
| 方法 | 端点 | 说明 |
|------|------|------|
| POST | /api/data/scan | 扫描目录，解析元数据入库 |
| GET | /api/data/images | 查询图片列表（支持过滤） |
| POST | /api/data/classify | 按点位/料号分类整理 |
| GET | /api/data/stats/{group} | 获取统计数据（OK/NG比例等） |
| DELETE | /api/data/images/{id} | 删除图片记录 |

### 4.2 相似度模块

#### 技术方案
```
输入图片 → ResNet50(预训练) → 2048维特征向量 → L2归一化 → 余弦相似度
```

#### 相似度评分标准
| 分数范围 | 含义 | 建议操作 |
|---------|------|---------|
| 0.9-1.0 | 极度相似 | 可能是重复图片 |
| 0.7-0.9 | 高度相似 | 同类正常样本 |
| 0.5-0.7 | 中等相似 | 需关注，可能边界样本 |
| 0.3-0.5 | 低相似 | 可能标注错误或特殊样本 |
| 0-0.3 | 不相似 | 建议人工复核 |

#### API端点
| 方法 | 端点 | 说明 |
|------|------|------|
| POST | /api/similarity/extract | 提取指定图片的特征向量 |
| POST | /api/similarity/batch | 批量提取特征向量 |
| POST | /api/similarity/compare | 计算两张图片相似度(0-1) |
| POST | /api/similarity/search | 相似图片检索（Top-K） |
| GET | /api/similarity/clusters/{group} | 获取聚类结果 |
| POST | /api/similarity/outliers | 检测异常样本 |

### 4.3 模型训练模块

#### 类别不平衡处理策略
| 策略 | 具体方法 |
|------|---------|
| 过采样 | 对NG样本进行数据增强，复制到约1:5比例 |
| 数据增强 | 旋转(±15°)、亮度调整、对比度变化、随机裁剪、高斯噪声 |
| 损失函数 | Focal Loss（自动降低简单样本权重） |
| 阈值调整 | 训练后根据验证集调整判定阈值，非默认0.5 |
| 类别权重 | NG类别权重设为OK的20倍 |

#### 训练配置
```json
{
  "model": "yolov8n-cls",
  "epochs": 50,
  "batch_size": 32,
  "img_size": 224,
  "augmentation": {
    "degrees": 15,
    "brightness": 0.2,
    "contrast": 0.2,
    "mosaic": 0.5
  },
  "class_weights": {"OK": 1.0, "NG": 20.0},
  "focal_loss": {"gamma": 2.0, "alpha": 0.25}
}
```

#### API端点
| 方法 | 端点 | 说明 |
|------|------|------|
| POST | /api/train/start | 启动训练任务 |
| GET | /api/train/status/{task_id} | 查询训练状态 |
| GET | /api/train/logs/{task_id} | 获取训练日志 |
| POST | /api/train/stop/{task_id} | 停止训练 |
| GET | /api/train/metrics/{task_id} | 获取训练指标 |

### 4.4 模型推理模块

#### 推理流程
```
请求图片 → 加载对应模型 → 预处理 → 推理 → 后处理 → 返回结果
```

#### API端点
| 方法 | 端点 | 说明 |
|------|------|------|
| POST | /api/infer/predict | 单张图片推理 |
| POST | /api/infer/batch | 批量推理 |
| GET | /api/infer/models | 列出可用模型 |
| GET | /api/infer/models/{group} | 获取指定组的模型信息 |
| POST | /api/infer/models/load | 预加载模型到GPU |
| POST | /api/infer/models/unload | 卸载模型释放显存 |

#### 推理响应示例
```json
{
  "image": "S00051_P080_XH_OK_L87_xxx.jpg",
  "prediction": "OK",
  "confidence": 0.87,
  "probabilities": {
    "OK": 0.87,
    "NG": 0.13
  },
  "defect_type": "XH",
  "model_version": "0.0.1",
  "similar_cases": [
    {"image": "yyy.jpg", "similarity": 0.91, "label": "OK"}
  ],
  "inference_time_ms": 12
}
```

---

## 5. 项目结构

```
smt-aoi-recheck/
├── app/
│   ├── __init__.py
│   ├── main.py                    # FastAPI 入口
│   ├── config.py                  # 配置管理
│   ├── api/
│   │   ├── __init__.py
│   │   ├── data.py                # 数据管理 API
│   │   ├── similarity.py          # 相似度 API
│   │   ├── train.py               # 训练 API
│   │   └── infer.py               # 推理 API
│   ├── services/
│   │   ├── __init__.py
│   │   ├── data_service.py        # 数据处理服务
│   │   ├── similarity_service.py  # 相似度服务
│   │   ├── train_service.py       # 训练服务
│   │   └── infer_service.py       # 推理服务
│   ├── core/
│   │   ├── __init__.py
│   │   ├── models.py              # YOLO分类器封装
│   │   ├── feature_extractor.py   # 特征提取(ResNet50)
│   │   └── augmentations.py       # 数据增强
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py             # Pydantic模型
│   └── utils/
│       ├── __init__.py
│       ├── parser.py              # 文件名解析
│       └── logger.py              # 日志工具
├── data/                          # 数据目录（挂载）
├── tests/
├── docs/
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

---

## 6. 依赖清单

```txt
fastapi>=0.100.0
uvicorn>=0.22.0
ultralytics>=8.0.0
torch>=2.0.0
torchvision>=0.15.0
opencv-python>=4.8.0
numpy>=1.24.0
pillow>=10.0.0
sqlalchemy>=2.0.0
aiosqlite>=0.19.0
pydantic>=2.0.0
python-multipart>=0.0.6
```

---

## 7. 部署说明

- **服务器**: office-242
- **GPU**: NVIDIA RTX 3090
- **部署方式**: Docker + docker-compose
- **数据挂载**: /data 映射到宿主机存储目录

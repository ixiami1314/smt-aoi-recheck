# SMT AOI AI复检系统 实现计划

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 构建一个完整的AI复检系统，对AOI输出的NG图片进行分类判断（真NG/假NG）

**Architecture:** FastAPI后端 + YOLOv8分类模型 + ResNet50特征提取 + SQLite元数据存储，按点位/料号独立训练模型

**Tech Stack:** Python 3.10+, FastAPI, Ultralytics YOLOv8, PyTorch, SQLite, Pydantic

---

## Phase 1: 项目初始化

### Task 1: 创建项目结构和依赖

**Files:**
- Create: `requirements.txt`
- Create: `app/__init__.py`
- Create: `app/config.py`
- Create: `app/main.py`
- Create: `.gitignore`

**Step 1: 创建 requirements.txt**

```txt
fastapi>=0.100.0
uvicorn[standard]>=0.22.0
ultralytics>=8.0.0
torch>=2.0.0
torchvision>=0.15.0
opencv-python>=4.8.0
numpy>=1.24.0
pillow>=10.0.0
sqlalchemy>=2.0.0
aiosqlite>=0.19.0
pydantic>=2.0.0
pydantic-settings>=2.0.0
python-multipart>=0.0.6
pytest>=7.0.0
pytest-asyncio>=0.21.0
httpx>=0.24.0
```

**Step 2: 创建 app/__init__.py**

```python
"""SMT AOI AI复检系统"""
__version__ = "0.1.0"
```

**Step 3: 创建 app/config.py**

```python
from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """应用配置"""
    app_name: str = "SMT AOI AI复检系统"
    debug: bool = False

    # 数据目录
    data_dir: Path = Path("/data")

    # 数据库
    database_url: str = "sqlite+aiosqlite:///data/metadata.db"

    # 模型配置
    default_model: str = "yolov8n-cls.pt"
    feature_model: str = "resnet50"
    max_gpu_models: int = 5
    img_size: int = 224

    # 训练配置
    default_epochs: int = 50
    default_batch_size: int = 32

    class Config:
        env_file = ".env"


settings = Settings()
```

**Step 4: 创建 app/main.py**

```python
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings

app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health_check():
    """健康检查"""
    return {"status": "ok", "version": "0.1.0"}


@app.get("/api/system/gpu")
async def gpu_status():
    """GPU状态"""
    import torch
    return {
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
```

**Step 5: 创建 .gitignore**

```gitignore
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# Virtual Environment
venv/
ENV/
env/
.venv/

# IDE
.idea/
.vscode/
*.swp
*.swo

# Testing
.pytest_cache/
.coverage
htmlcov/

# Models (large files)
*.pt
*.pth
*.onnx

# Data
data/

# Logs
*.log
logs/

# Environment
.env
.env.local
```

**Step 6: 验证项目结构**

Run: `ls -la app/`
Expected: 显示 `__init__.py`, `config.py`, `main.py`

**Step 7: 提交**

```bash
git add requirements.txt app/ .gitignore
git commit -m "feat: 初始化项目结构和依赖"
```

---

### Task 2: 创建 Pydantic 数据模型

**Files:**
- Create: `app/models/__init__.py`
- Create: `app/models/schemas.py`
- Create: `app/models/database.py`
- Create: `tests/__init__.py`
- Create: `tests/test_schemas.py`

**Step 1: 创建 app/models/__init__.py**

```python
from app.models.schemas import *
from app.models.database import Base, engine, get_db
```

**Step 2: 创建 app/models/schemas.py**

```python
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field


class GroupType(str, Enum):
    """分组类型"""
    POINT = "point"
    PART = "part"


class DefectType(str, Enum):
    """缺陷类型"""
    XH = "XH"  # 虚焊
    QS = "QS"  # 缺锡
    LT = "LT"  # 连锡
    QJ = "QJ"  # 缺件
    PY = "PY"  # 偏移
    UNKNOWN = "UNKNOWN"


class LabelType(str, Enum):
    """标签类型"""
    OK = "OK"  # 假NG（人工确认正常）
    NG = "NG"  # 真NG（人工确认缺陷）


class ImageMeta(BaseModel):
    """图片元数据"""
    id: Optional[int] = None
    filename: str
    station: str
    point: str
    defect_type: DefectType
    label: LabelType
    part_no: str
    board_no: str
    side: str
    version: str
    file_path: Path
    group_type: GroupType
    group_id: str
    created_at: datetime = Field(default_factory=datetime.now)


class ImageMetaCreate(BaseModel):
    """创建图片元数据"""
    filename: str
    file_path: str


class ImageMetaResponse(BaseModel):
    """图片元数据响应"""
    id: int
    filename: str
    station: str
    point: str
    defect_type: str
    label: str
    part_no: str
    board_no: str
    side: str
    version: str
    file_path: str
    group_type: str
    group_id: str
    created_at: datetime

    class Config:
        from_attributes = True


class ImageListResponse(BaseModel):
    """图片列表响应"""
    total: int
    items: list[ImageMetaResponse]


class ScanRequest(BaseModel):
    """扫描请求"""
    group_type: GroupType
    directory: str


class ScanResponse(BaseModel):
    """扫描响应"""
    scanned: int
    added: int
    skipped: int
    errors: list[str] = []


class StatsResponse(BaseModel):
    """统计数据响应"""
    group_id: str
    group_type: str
    total: int
    ok_count: int
    ng_count: int
    ok_ratio: float
    defect_distribution: dict[str, int]
```

**Step 3: 创建 app/models/database.py**

```python
from datetime import datetime
from typing import AsyncGenerator

from sqlalchemy import Column, Integer, String, DateTime, Enum, create_engine
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app.config import settings

engine = create_async_engine(settings.database_url, echo=settings.debug)

async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with async_session() as session:
        try:
            yield session
        finally:
            await session.close()


async def init_db():
    """初始化数据库"""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
```

**Step 4: 创建测试 tests/test_schemas.py**

```python
import pytest
from app.models.schemas import ImageMeta, DefectType, LabelType, GroupType


def test_defect_type_enum():
    """测试缺陷类型枚举"""
    assert DefectType.XH.value == "XH"
    assert DefectType.QS.value == "QS"


def test_label_type_enum():
    """测试标签类型枚举"""
    assert LabelType.OK.value == "OK"
    assert LabelType.NG.value == "NG"


def test_image_meta_creation():
    """测试图片元数据创建"""
    meta = ImageMeta(
        filename="S00051_P080_XH_OK_L87_051-005458-00-TOP-V01.jpg",
        station="S00051",
        point="P080",
        defect_type=DefectType.XH,
        label=LabelType.OK,
        part_no="L87",
        board_no="051-005458-00",
        side="TOP",
        version="V01",
        file_path="/data/test.jpg",
        group_type=GroupType.POINT,
        group_id="P080",
    )
    assert meta.station == "S00051"
    assert meta.point == "P080"
    assert meta.defect_type == DefectType.XH
```

**Step 5: 运行测试验证**

Run: `python -m pytest tests/test_schemas.py -v`
Expected: 3 tests passed

**Step 6: 提交**

```bash
git add app/models/ tests/
git commit -m "feat: 添加Pydantic数据模型"
```

---

### Task 3: 创建数据库模型

**Files:**
- Create: `app/models/db_models.py`
- Create: `tests/test_db_models.py`

**Step 1: 创建 app/models/db_models.py**

```python
from datetime import datetime

from sqlalchemy import Column, Integer, String, DateTime, Float, Text
from sqlalchemy import ForeignKey
from sqlalchemy.orm import relationship

from app.models.database import Base


class ImageRecord(Base):
    """图片记录表"""
    __tablename__ = "images"

    id = Column(Integer, primary_key=True, autoincrement=True)
    filename = Column(String(255), nullable=False, index=True)
    station = Column(String(50), index=True)
    point = Column(String(50), index=True)
    defect_type = Column(String(10), index=True)
    label = Column(String(10), index=True)
    part_no = Column(String(50), index=True)
    board_no = Column(String(100))
    side = Column(String(10))
    version = Column(String(20))
    file_path = Column(String(500), nullable=False)
    group_type = Column(String(20), index=True)  # point / part
    group_id = Column(String(50), index=True)
    feature_vector = Column(Text, nullable=True)  # JSON存储特征向量
    created_at = Column(DateTime, default=datetime.now)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)


class ModelRecord(Base):
    """模型记录表"""
    __tablename__ = "models"

    id = Column(Integer, primary_key=True, autoincrement=True)
    group_type = Column(String(20), nullable=False)
    group_id = Column(String(50), nullable=False)
    version = Column(String(20), nullable=False)
    file_path = Column(String(500), nullable=False)
    config = Column(Text)  # JSON存储训练配置
    metrics = Column(Text)  # JSON存储评估指标
    accuracy = Column(Float)
    precision = Column(Float)
    recall = Column(Float)
    f1_score = Column(Float)
    created_at = Column(DateTime, default=datetime.now)
    is_active = Column(Integer, default=1)  # 是否启用


class TrainTask(Base):
    """训练任务表"""
    __tablename__ = "train_tasks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    task_id = Column(String(50), unique=True, nullable=False)
    group_type = Column(String(20), nullable=False)
    group_id = Column(String(50), nullable=False)
    status = Column(String(20), default="pending")  # pending, running, completed, failed
    progress = Column(Integer, default=0)  # 0-100
    config = Column(Text)  # JSON存储训练配置
    logs = Column(Text)
    error_message = Column(Text)
    model_id = Column(Integer, ForeignKey("models.id"), nullable=True)
    created_at = Column(DateTime, default=datetime.now)
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
```

**Step 2: 更新 app/models/__init__.py**

```python
from app.models.schemas import *
from app.models.database import Base, engine, get_db, init_db
from app.models.db_models import ImageRecord, ModelRecord, TrainTask
```

**Step 3: 提交**

```bash
git add app/models/
git commit -m "feat: 添加数据库模型定义"
```

---

## Phase 2: 工具模块

### Task 4: 文件名解析器

**Files:**
- Create: `app/utils/__init__.py`
- Create: `app/utils/parser.py`
- Create: `tests/test_parser.py`

**Step 1: 创建 app/utils/__init__.py**

```python
from app.utils.parser import FileNameParser
```

**Step 2: 创建 app/utils/parser.py**

```python
import re
from pathlib import Path
from typing import Optional
from dataclasses import dataclass

from app.models.schemas import DefectType, LabelType


@dataclass
class ParsedFileName:
    """解析后的文件名"""
    station: str
    point: str
    defect_type: DefectType
    label: LabelType
    part_no: str
    board_no: str
    side: str
    version: str


class FileNameParser:
    """AOI图片文件名解析器

    文件名格式: S00051_P080_XH_OK_L87_051-005458-00-TOP-V01.jpg
    """

    # 支持的缺陷类型
    DEFECT_TYPES = {"XH", "QS", "LT", "QJ", "PY"}

    # 支持的标签类型
    LABEL_TYPES = {"OK", "NG"}

    @classmethod
    def parse(cls, filename: str) -> Optional[ParsedFileName]:
        """解析文件名"""
        # 移除扩展名
        name = Path(filename).stem

        # 按下划线分割
        parts = name.split("_")

        if len(parts) < 8:
            return None

        try:
            station = parts[0]
            point = parts[1]
            defect_code = parts[2]
            label = parts[3]
            part_no = parts[4]
            board_no = parts[5]
            side = parts[6]
            version = parts[7] if len(parts) > 7 else "V01"

            # 验证缺陷类型
            if defect_code not in cls.DEFECT_TYPES:
                defect_type = DefectType.UNKNOWN
            else:
                defect_type = DefectType(defect_code)

            # 验证标签
            if label not in cls.LABEL_TYPES:
                return None

            return ParsedFileName(
                station=station,
                point=point,
                defect_type=defect_type,
                label=LabelType(label),
                part_no=part_no,
                board_no=board_no,
                side=side,
                version=version,
            )
        except (IndexError, ValueError):
            return None

    @classmethod
    def validate(cls, filename: str) -> bool:
        """验证文件名格式"""
        return cls.parse(filename) is not None
```

**Step 3: 创建测试 tests/test_parser.py**

```python
import pytest
from app.utils.parser import FileNameParser, ParsedFileName
from app.models.schemas import DefectType, LabelType


def test_parse_valid_filename():
    """测试解析有效文件名"""
    result = FileNameParser.parse("S00051_P080_XH_OK_L87_051-005458-00-TOP-V01.jpg")

    assert result is not None
    assert result.station == "S00051"
    assert result.point == "P080"
    assert result.defect_type == DefectType.XH
    assert result.label == LabelType.OK
    assert result.part_no == "L87"
    assert result.board_no == "051-005458-00"
    assert result.side == "TOP"
    assert result.version == "V01"


def test_parse_ng_label():
    """测试NG标签"""
    result = FileNameParser.parse("S00051_P080_LT_NG_L87_051-005458-00-TOP-V01.jpg")

    assert result is not None
    assert result.label == LabelType.NG
    assert result.defect_type == DefectType.LT


def test_parse_invalid_filename():
    """测试无效文件名"""
    result = FileNameParser.parse("invalid.jpg")
    assert result is None


def test_parse_short_filename():
    """测试字段不足的文件名"""
    result = FileNameParser.parse("S00051_P080_XH.jpg")
    assert result is None


def test_validate():
    """测试验证方法"""
    assert FileNameParser.validate("S00051_P080_XH_OK_L87_051-005458-00-TOP-V01.jpg") is True
    assert FileNameParser.validate("invalid.jpg") is False
```

**Step 4: 运行测试**

Run: `python -m pytest tests/test_parser.py -v`
Expected: 5 tests passed

**Step 5: 提交**

```bash
git add app/utils/ tests/test_parser.py
git commit -m "feat: 添加文件名解析器"
```

---

### Task 5: 日志工具

**Files:**
- Create: `app/utils/logger.py`

**Step 1: 创建 app/utils/logger.py**

```python
import logging
import sys
from pathlib import Path
from datetime import datetime

from app.config import settings


def setup_logger(name: str = "smt-aoi") -> logging.Logger:
    """配置日志器"""
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG if settings.debug else logging.INFO)

    # 控制台处理器
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG if settings.debug else logging.INFO)

    # 格式
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    console_handler.setFormatter(formatter)

    # 添加处理器
    if not logger.handlers:
        logger.addHandler(console_handler)

    return logger


# 全局日志器
logger = setup_logger()
```

**Step 2: 更新 app/utils/__init__.py**

```python
from app.utils.parser import FileNameParser
from app.utils.logger import logger, setup_logger
```

**Step 3: 提交**

```bash
git add app/utils/
git commit -m "feat: 添加日志工具"
```

---

## Phase 3: 数据管理模块

### Task 6: 数据服务

**Files:**
- Create: `app/services/__init__.py`
- Create: `app/services/data_service.py`
- Create: `tests/test_data_service.py`

**Step 1: 创建 app/services/__init__.py**

```python
from app.services.data_service import DataService
```

**Step 2: 创建 app/services/data_service.py**

```python
import json
from pathlib import Path
from typing import Optional
import asyncio
from datetime import datetime

from sqlalchemy import select, func, delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db_models import ImageRecord
from app.models.schemas import (
    GroupType, DefectType, LabelType,
    ImageMeta, ImageMetaResponse, ImageListResponse,
    ScanRequest, ScanResponse, StatsResponse
)
from app.utils.parser import FileNameParser
from app.utils.logger import logger


class DataService:
    """数据管理服务"""

    def __init__(self, db: AsyncSession, data_dir: Path):
        self.db = db
        self.data_dir = data_dir

    async def scan_directory(
        self,
        group_type: GroupType,
        directory: str
    ) -> ScanResponse:
        """扫描目录并导入图片元数据"""
        scan_path = Path(directory)
        if not scan_path.is_absolute():
            scan_path = self.data_dir / scan_path

        if not scan_path.exists():
            raise ValueError(f"目录不存在: {scan_path}")

        scanned = 0
        added = 0
        skipped = 0
        errors = []

        # 支持的图片扩展名
        image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

        # 递归扫描所有图片
        for ext in image_extensions:
            for img_path in scan_path.rglob(f"*{ext}"):
                scanned += 1

                try:
                    # 解析文件名
                    parsed = FileNameParser.parse(img_path.name)
                    if parsed is None:
                        skipped += 1
                        continue

                    # 检查是否已存在
                    existing = await self._get_by_filename(img_path.name)
                    if existing:
                        skipped += 1
                        continue

                    # 确定分组ID
                    group_id = parsed.point if group_type == GroupType.POINT else parsed.part_no

                    # 创建记录
                    record = ImageRecord(
                        filename=img_path.name,
                        station=parsed.station,
                        point=parsed.point,
                        defect_type=parsed.defect_type.value,
                        label=parsed.label.value,
                        part_no=parsed.part_no,
                        board_no=parsed.board_no,
                        side=parsed.side,
                        version=parsed.version,
                        file_path=str(img_path),
                        group_type=group_type.value,
                        group_id=group_id,
                    )

                    self.db.add(record)
                    added += 1

                except Exception as e:
                    errors.append(f"{img_path.name}: {str(e)}")

        await self.db.commit()

        logger.info(f"扫描完成: scanned={scanned}, added={added}, skipped={skipped}")

        return ScanResponse(
            scanned=scanned,
            added=added,
            skipped=skipped,
            errors=errors,
        )

    async def _get_by_filename(self, filename: str) -> Optional[ImageRecord]:
        """根据文件名获取记录"""
        stmt = select(ImageRecord).where(ImageRecord.filename == filename)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def get_images(
        self,
        group_type: Optional[GroupType] = None,
        group_id: Optional[str] = None,
        label: Optional[LabelType] = None,
        defect_type: Optional[DefectType] = None,
        skip: int = 0,
        limit: int = 100,
    ) -> ImageListResponse:
        """查询图片列表"""
        stmt = select(ImageRecord)

        if group_type:
            stmt = stmt.where(ImageRecord.group_type == group_type.value)
        if group_id:
            stmt = stmt.where(ImageRecord.group_id == group_id)
        if label:
            stmt = stmt.where(ImageRecord.label == label.value)
        if defect_type:
            stmt = stmt.where(ImageRecord.defect_type == defect_type.value)

        # 统计总数
        count_stmt = select(func.count()).select_from(stmt.subquery())
        total = await self.db.scalar(count_stmt)

        # 分页
        stmt = stmt.offset(skip).limit(limit).order_by(ImageRecord.created_at.desc())
        result = await self.db.execute(stmt)
        records = result.scalars().all()

        items = [self._record_to_response(r) for r in records]

        return ImageListResponse(total=total or 0, items=items)

    async def get_stats(self, group_type: GroupType, group_id: str) -> StatsResponse:
        """获取统计数据"""
        # 基础查询条件
        base_filter = (
            (ImageRecord.group_type == group_type.value) &
            (ImageRecord.group_id == group_id)
        )

        # 总数
        total = await self.db.scalar(
            select(func.count()).where(base_filter)
        ) or 0

        # OK数量
        ok_count = await self.db.scalar(
            select(func.count()).where(base_filter & (ImageRecord.label == "OK"))
        ) or 0

        # NG数量
        ng_count = await self.db.scalar(
            select(func.count()).where(base_filter & (ImageRecord.label == "NG"))
        ) or 0

        # 缺陷类型分布
        defect_stmt = (
            select(ImageRecord.defect_type, func.count())
            .where(base_filter)
            .group_by(ImageRecord.defect_type)
        )
        defect_result = await self.db.execute(defect_stmt)
        defect_distribution = {row[0]: row[1] for row in defect_result}

        ok_ratio = ok_count / total if total > 0 else 0.0

        return StatsResponse(
            group_id=group_id,
            group_type=group_type.value,
            total=total,
            ok_count=ok_count,
            ng_count=ng_count,
            ok_ratio=ok_ratio,
            defect_distribution=defect_distribution,
        )

    async def delete_image(self, image_id: int) -> bool:
        """删除图片记录"""
        stmt = delete(ImageRecord).where(ImageRecord.id == image_id)
        result = await self.db.execute(stmt)
        await self.db.commit()
        return result.rowcount > 0

    def _record_to_response(self, record: ImageRecord) -> ImageMetaResponse:
        """将数据库记录转换为响应模型"""
        return ImageMetaResponse(
            id=record.id,
            filename=record.filename,
            station=record.station,
            point=record.point,
            defect_type=record.defect_type,
            label=record.label,
            part_no=record.part_no,
            board_no=record.board_no,
            side=record.side,
            version=record.version,
            file_path=record.file_path,
            group_type=record.group_type,
            group_id=record.group_id,
            created_at=record.created_at,
        )
```

**Step 3: 提交**

```bash
git add app/services/
git commit -m "feat: 添加数据管理服务"
```

---

### Task 7: 数据管理 API

**Files:**
- Create: `app/api/__init__.py`
- Create: `app/api/data.py`
- Modify: `app/main.py`

**Step 1: 创建 app/api/__init__.py**

```python
from app.api import data
```

**Step 2: 创建 app/api/data.py**

```python
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import get_db
from app.models.schemas import (
    GroupType, LabelType, DefectType,
    ScanRequest, ScanResponse, ImageListResponse, StatsResponse
)
from app.services.data_service import DataService
from app.config import settings

router = APIRouter(prefix="/api/data", tags=["数据管理"])


def get_data_service(db: AsyncSession = Depends(get_db)) -> DataService:
    return DataService(db, settings.data_dir)


@router.post("/scan", response_model=ScanResponse)
async def scan_directory(
    request: ScanRequest,
    service: DataService = Depends(get_data_service),
):
    """扫描目录，解析元数据入库"""
    try:
        return await service.scan_directory(request.group_type, request.directory)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/images", response_model=ImageListResponse)
async def list_images(
    group_type: Optional[GroupType] = None,
    group_id: Optional[str] = None,
    label: Optional[LabelType] = None,
    defect_type: Optional[DefectType] = None,
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    service: DataService = Depends(get_data_service),
):
    """查询图片列表"""
    return await service.get_images(
        group_type=group_type,
        group_id=group_id,
        label=label,
        defect_type=defect_type,
        skip=skip,
        limit=limit,
    )


@router.get("/stats/{group_type}/{group_id}", response_model=StatsResponse)
async def get_stats(
    group_type: GroupType,
    group_id: str,
    service: DataService = Depends(get_data_service),
):
    """获取统计数据"""
    return await service.get_stats(group_type, group_id)


@router.delete("/images/{image_id}")
async def delete_image(
    image_id: int,
    service: DataService = Depends(get_data_service),
):
    """删除图片记录"""
    success = await service.delete_image(image_id)
    if not success:
        raise HTTPException(status_code=404, detail="图片不存在")
    return {"message": "删除成功"}
```

**Step 3: 更新 app/main.py**

```python
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.api import data
from app.models.database import init_db

app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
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
    import torch
    return {
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
```

**Step 4: 提交**

```bash
git add app/api/ app/main.py
git commit -m "feat: 添加数据管理API"
```

---

## Phase 4: 核心模块

### Task 8: 特征提取器

**Files:**
- Create: `app/core/__init__.py`
- Create: `app/core/feature_extractor.py`
- Create: `tests/test_feature_extractor.py`

**Step 1: 创建 app/core/__init__.py**

```python
from app.core.feature_extractor import FeatureExtractor
```

**Step 2: 创建 app/core/feature_extractor.py**

```python
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from pathlib import Path
from typing import Optional


class FeatureExtractor:
    """基于ResNet50的特征提取器"""

    def __init__(self, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # 加载预训练ResNet50
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)

        # 移除最后的全连接层，保留特征提取部分
        self.model = nn.Sequential(*list(resnet.children())[:-1])
        self.model.to(self.device)
        self.model.eval()

        # 图像预处理
        self.preprocess = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])

    def extract(self, image_path: str) -> np.ndarray:
        """提取图像特征向量

        Args:
            image_path: 图像路径

        Returns:
            2048维特征向量（已L2归一化）
        """
        # 加载图像
        img = Image.open(image_path).convert("RGB")

        # 预处理
        img_tensor = self.preprocess(img).unsqueeze(0).to(self.device)

        # 提取特征
        with torch.no_grad():
            features = self.model(img_tensor)

        # 展平并转为numpy
        features = features.squeeze().cpu().numpy()

        # L2归一化
        norm = np.linalg.norm(features)
        if norm > 0:
            features = features / norm

        return features

    def extract_batch(self, image_paths: list[str]) -> np.ndarray:
        """批量提取特征

        Args:
            image_paths: 图像路径列表

        Returns:
            N x 2047 特征矩阵
        """
        features = []
        for path in image_paths:
            feat = self.extract(path)
            features.append(feat)
        return np.array(features)

    @staticmethod
    def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
        """计算余弦相似度（向量已归一化，直接点积即可）"""
        return float(np.dot(vec1, vec2))


# 全局特征提取器实例
_extractor: Optional[FeatureExtractor] = None


def get_extractor() -> FeatureExtractor:
    """获取全局特征提取器实例"""
    global _extractor
    if _extractor is None:
        _extractor = FeatureExtractor()
    return _extractor
```

**Step 3: 创建测试 tests/test_feature_extractor.py**

```python
import pytest
import numpy as np
from pathlib import Path


class TestFeatureExtractor:
    """特征提取器测试"""

    def test_cosine_similarity_identical(self):
        """测试相同向量的相似度"""
        from app.core.feature_extractor import FeatureExtractor

        vec = np.random.randn(2048)
        vec = vec / np.linalg.norm(vec)

        sim = FeatureExtractor.cosine_similarity(vec, vec)
        assert abs(sim - 1.0) < 1e-6

    def test_cosine_similarity_orthogonal(self):
        """测试正交向量的相似度"""
        from app.core.feature_extractor import FeatureExtractor

        vec1 = np.array([1.0, 0.0, 0.0])
        vec2 = np.array([0.0, 1.0, 0.0])

        sim = FeatureExtractor.cosine_similarity(vec1, vec2)
        assert abs(sim) < 1e-6
```

**Step 4: 运行测试**

Run: `python -m pytest tests/test_feature_extractor.py -v`
Expected: 2 tests passed

**Step 5: 提交**

```bash
git add app/core/ tests/test_feature_extractor.py
git commit -m "feat: 添加特征提取器"
```

---

### Task 9: YOLO分类器封装

**Files:**
- Create: `app/core/classifier.py`

**Step 1: 创建 app/core/classifier.py**

```python
import json
import time
from pathlib import Path
from typing import Optional, Dict, Any
from collections import OrderedDict

import torch
import numpy as np
from ultralytics import YOLO

from app.utils.logger import logger


class YOLOClassifier:
    """YOLO分类器封装"""

    def __init__(
        self,
        model_path: str,
        device: Optional[str] = None,
    ):
        self.model_path = model_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.class_names = ["NG", "OK"]  # 默认类别

    def load(self):
        """加载模型"""
        if self.model is None:
            logger.info(f"加载模型: {self.model_path}")
            self.model = YOLO(self.model_path)
            self.model.to(self.device)
            # 更新类别名称
            if hasattr(self.model, "names"):
                self.class_names = list(self.model.names.values())

    def unload(self):
        """卸载模型释放显存"""
        if self.model is not None:
            del self.model
            self.model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info(f"卸载模型: {self.model_path}")

    def predict(
        self,
        image_path: str,
        conf_threshold: float = 0.5,
    ) -> Dict[str, Any]:
        """执行推理

        Args:
            image_path: 图像路径
            conf_threshold: 置信度阈值

        Returns:
            预测结果字典
        """
        self.load()

        start_time = time.time()

        # 执行推理
        results = self.model(image_path, verbose=False)

        # 解析结果
        result = results[0]
        probs = result.probs

        # 获取概率分布
        probabilities = {
            self.class_names[i]: float(probs.data[i])
            for i in range(len(self.class_names))
        }

        # 获取预测类别和置信度
        pred_idx = probs.top1
        prediction = self.class_names[pred_idx]
        confidence = float(probs.top1conf)

        inference_time = (time.time() - start_time) * 1000  # ms

        return {
            "prediction": prediction,
            "confidence": confidence,
            "probabilities": probabilities,
            "inference_time_ms": round(inference_time, 2),
        }

    def predict_batch(
        self,
        image_paths: list[str],
        conf_threshold: float = 0.5,
    ) -> list[Dict[str, Any]]:
        """批量推理"""
        return [self.predict(p, conf_threshold) for p in image_paths]


class ModelManager:
    """模型管理器 - 管理多个模型的加载/卸载"""

    def __init__(self, max_models: int = 5):
        self.max_models = max_models
        self.models: OrderedDict[str, YOLOClassifier] = OrderedDict()

    def get_model(
        self,
        group_type: str,
        group_id: str,
        model_path: str,
    ) -> YOLOClassifier:
        """获取模型（如未加载则加载）"""
        key = f"{group_type}_{group_id}"

        if key in self.models:
            # 移到末尾（LRU）
            self.models.move_to_end(key)
            return self.models[key]

        # 检查是否需要卸载旧模型
        while len(self.models) >= self.max_models:
            oldest_key = next(iter(self.models))
            self.models[oldest_key].unload()
            del self.models[oldest_key]
            logger.info(f"LRU卸载模型: {oldest_key}")

        # 加载新模型
        classifier = YOLOClassifier(model_path)
        classifier.load()
        self.models[key] = classifier

        return classifier

    def unload_model(self, group_type: str, group_id: str) -> bool:
        """卸载指定模型"""
        key = f"{group_type}_{group_id}"

        if key in self.models:
            self.models[key].unload()
            del self.models[key]
            return True
        return False

    def list_loaded(self) -> list[str]:
        """列出已加载的模型"""
        return list(self.models.keys())


# 全局模型管理器
_manager: Optional[ModelManager] = None


def get_model_manager(max_models: int = 5) -> ModelManager:
    """获取全局模型管理器"""
    global _manager
    if _manager is None:
        _manager = ModelManager(max_models)
    return _manager


# 更新 app/core/__init__.py
# from app.core.feature_extractor import FeatureExtractor
# from app.core.classifier import YOLOClassifier, ModelManager, get_model_manager

"""
**Step 2: 提交**

```bash
git add app/core/
git commit -m "feat: 添加YOLO分类器封装"
```
"""

# === Task 10: 数据增强模块 ===

"""
**Files:**
- Create: `app/core/augmentations.py`

**Step 1: 创建 app/core/augmentations.py**
"""

# ```python
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple
import shutil


def get_training_augmentation():
    """获取训练数据增强管道"""
    return A.Compose([
        # 旋转
        A.Rotate(limit=15, p=0.5),
        # 亮度对比度
        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.5
        ),
        # 高斯噪声
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
        # 模糊
        A.GaussianBlur(blur_limit=(3, 7), p=0.3),
        # 水平翻转
        A.HorizontalFlip(p=0.3),
        # 随机裁剪后缩放回原尺寸
        A.RandomResizedCrop(
            height=224,
            width=224,
            scale=(0.8, 1.0),
            p=0.3
        ),
        # CoarseDropout (模拟遮挡)
        A.CoarseDropout(
            max_holes=8,
            max_height=16,
            max_width=16,
            p=0.2
        ),
    ])


def get_validation_augmentation():
    """获取验证数据增强管道（仅预处理）"""
    return A.Compose([
        A.Resize(224, 224),
    ])


def balance_dataset(
    source_dir: Path,
    target_dir: Path,
    target_ratio: float = 0.2,  # NG:OK 目标比例
    augment_times: int = 5,
):
    """
    平衡数据集 - 对NG样本进行过采样增强

    Args:
        source_dir: 源目录 (包含 OK/ 和 NG/ 子目录)
        target_dir: 目标目录
        target_ratio: NG:OK 目标比例
        augment_times: 每张NG图片增强次数
    """
    ok_dir = source_dir / "OK"
    ng_dir = source_dir / "NG"

    target_ok_dir = target_dir / "OK"
    target_ng_dir = target_dir / "NG"

    target_ok_dir.mkdir(parents=True, exist_ok=True)
    target_ng_dir.mkdir(parents=True, exist_ok=True)

    # 统计数量
    ok_images = list(ok_dir.glob("*.jpg")) + list(ok_dir.glob("*.png"))
    ng_images = list(ng_dir.glob("*.jpg")) + list(ng_dir.glob("*.png"))

    ok_count = len(ok_images)
    ng_count = len(ng_images)

    print(f"原始数量: OK={ok_count}, NG={ng_count}")

    # 复制OK图片
    for img_path in ok_images:
        shutil.copy(img_path, target_ok_dir / img_path.name)

    # 计算需要的NG数量
    target_ng_count = int(ok_count * target_ratio)

    # 获取增强管道
    augmentation = get_training_augmentation()

    # 对NG图片进行增强
    current_ng_count = 0
    round_num = 0

    while current_ng_count < target_ng_count:
        for img_path in ng_images:
            if current_ng_count >= target_ng_count:
                break

            # 读取图片
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # 应用增强
            augmented = augmentation(image=img)["image"]

            # 保存
            aug_name = f"{img_path.stem}_aug_{round_num}_{current_ng_count}.jpg"
            aug_path = target_ng_dir / aug_name
            cv2.imwrite(str(aug_path), cv2.cvtColor(augmented, cv2.COLOR_RGB2BGR))

            current_ng_count += 1

        round_num += 1

    # 也复制原始NG图片
    for img_path in ng_images:
        shutil.copy(img_path, target_ng_dir / img_path.name)

    print(f"平衡后数量: OK={ok_count}, NG={target_ng_count + ng_count}")
    print(f"实际比例: 1:{(target_ng_count + ng_count) / ok_count:.2f}")
# ```

"""
**Step 2: 更新 requirements.txt**

添加:
```txt
albumentations>=1.3.0
```

**Step 3: 提交**

```bash
git add app/core/augmentations.py requirements.txt
git commit -m "feat: 添加数据增强模块"
```
"""

# === Task 11: 相似度服务 ===

"""
**Files:**
- Create: `app/services/similarity_service.py`
"""

# ```python
import json
import numpy as np
from pathlib import Path
from typing import Optional, List
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db_models import ImageRecord
from app.core.feature_extractor import FeatureExtractor, get_extractor
from app.models.schemas import GroupType
from app.utils.logger import logger


class SimilarityService:
    """相似度服务"""

    def __init__(self, db: AsyncSession):
        self.db = db
        self.extractor = get_extractor()

    async def extract_features(self, image_id: int) -> dict:
        """提取单张图片特征"""
        # 获取图片记录
        stmt = select(ImageRecord).where(ImageRecord.id == image_id)
        result = await self.db.execute(stmt)
        record = result.scalar_one_or_none()

        if not record:
            raise ValueError(f"图片不存在: {image_id}")

        # 提取特征
        features = self.extractor.extract(record.file_path)

        # 存储到数据库
        record.feature_vector = json.dumps(features.tolist())
        await self.db.commit()

        return {
            "image_id": image_id,
            "filename": record.filename,
            "feature_dim": len(features),
        }

    async def extract_batch(
        self,
        group_type: GroupType,
        group_id: str,
    ) -> dict:
        """批量提取特征"""
        # 获取图片列表
        stmt = (
            select(ImageRecord)
            .where(
                ImageRecord.group_type == group_type.value,
                ImageRecord.group_id == group_id,
            )
        )
        result = await self.db.execute(stmt)
        records = result.scalars().all()

        extracted = 0
        errors = []

        for record in records:
            try:
                features = self.extractor.extract(record.file_path)
                record.feature_vector = json.dumps(features.tolist())
                extracted += 1
            except Exception as e:
                errors.append(f"{record.filename}: {str(e)}")

        await self.db.commit()

        return {
            "total": len(records),
            "extracted": extracted,
            "errors": errors,
        }

    async def compare(
        self,
        image_id_1: int,
        image_id_2: int,
    ) -> dict:
        """比较两张图片相似度"""
        # 获取特征
        vec1 = await self._get_features(image_id_1)
        vec2 = await self._get_features(image_id_2)

        similarity = FeatureExtractor.cosine_similarity(vec1, vec2)

        return {
            "image_id_1": image_id_1,
            "image_id_2": image_id_2,
            "similarity": round(similarity, 4),
        }

    async def search_similar(
        self,
        image_id: int,
        top_k: int = 10,
        group_type: Optional[GroupType] = None,
        group_id: Optional[str] = None,
    ) -> dict:
        """搜索相似图片"""
        # 获取查询图片特征
        query_vec = await self._get_features(image_id)

        # 获取对比图片
        stmt = select(ImageRecord).where(ImageRecord.feature_vector.isnot(None))
        if group_type:
            stmt = stmt.where(ImageRecord.group_type == group_type.value)
        if group_id:
            stmt = stmt.where(ImageRecord.group_id == group_id)

        result = await self.db.execute(stmt)
        records = result.scalars().all()

        # 计算相似度
        similarities = []
        for record in records:
            if record.id == image_id:
                continue

            vec = np.array(json.loads(record.feature_vector))
            sim = FeatureExtractor.cosine_similarity(query_vec, vec)
            similarities.append({
                "image_id": record.id,
                "filename": record.filename,
                "label": record.label,
                "similarity": round(sim, 4),
            })

        # 排序取Top-K
        similarities.sort(key=lambda x: x["similarity"], reverse=True)
        top_results = similarities[:top_k]

        return {
            "query_image_id": image_id,
            "results": top_results,
        }

    async def detect_outliers(
        self,
        group_type: GroupType,
        group_id: str,
        threshold: float = 0.3,
    ) -> dict:
        """检测异常样本（与同类平均相似度过低的样本）"""
        # 获取该组所有有特征的图片
        stmt = (
            select(ImageRecord)
            .where(
                ImageRecord.group_type == group_type.value,
                ImageRecord.group_id == group_id,
                ImageRecord.feature_vector.isnot(None),
            )
        )
        result = await self.db.execute(stmt)
        records = result.scalars().all()

        if len(records) < 2:
            return {"outliers": [], "message": "样本数量不足"}

        # 计算每张图片与组内其他图片的平均相似度
        features = []
        for record in records:
            vec = np.array(json.loads(record.feature_vector))
            features.append(vec)

        features_matrix = np.array(features)

        # 计算两两相似度
        sim_matrix = cosine_similarity(features_matrix)

        # 计算每张图片的平均相似度（排除自身）
        outliers = []
        for i, record in enumerate(records):
            # 排除自身
            sims = np.delete(sim_matrix[i], i)
            avg_sim = np.mean(sims)

            if avg_sim < threshold:
                outliers.append({
                    "image_id": record.id,
                    "filename": record.filename,
                    "label": record.label,
                    "avg_similarity": round(avg_sim, 4),
                })

        return {
            "group_id": group_id,
            "total_samples": len(records),
            "outliers": outliers,
            "threshold": threshold,
        }

    async def cluster(
        self,
        group_type: GroupType,
        group_id: str,
        n_clusters: int = 3,
    ) -> dict:
        """聚类分析"""
        # 获取特征
        stmt = (
            select(ImageRecord)
            .where(
                ImageRecord.group_type == group_type.value,
                ImageRecord.group_id == group_id,
                ImageRecord.feature_vector.isnot(None),
            )
        )
        result = await self.db.execute(stmt)
        records = result.scalars().all()

        if len(records) < n_clusters:
            return {"clusters": [], "message": "样本数量不足"}

        # 构建特征矩阵
        features = []
        for record in records:
            vec = np.array(json.loads(record.feature_vector))
            features.append(vec)

        features_matrix = np.array(features)

        # KMeans聚类
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(features_matrix)

        # 组织结果
        clusters = {i: [] for i in range(n_clusters)}
        for i, record in enumerate(records):
            clusters[labels[i]].append({
                "image_id": record.id,
                "filename": record.filename,
                "label": record.label,
            })

        return {
            "group_id": group_id,
            "n_clusters": n_clusters,
            "clusters": clusters,
        }

    async def _get_features(self, image_id: int) -> np.ndarray:
        """获取图片特征，如不存在则提取"""
        stmt = select(ImageRecord).where(ImageRecord.id == image_id)
        result = await self.db.execute(stmt)
        record = result.scalar_one_or_none()

        if not record:
            raise ValueError(f"图片不存在: {image_id}")

        if record.feature_vector:
            return np.array(json.loads(record.feature_vector))

        # 提取特征
        features = self.extractor.extract(record.file_path)
        record.feature_vector = json.dumps(features.tolist())
        await self.db.commit()

        return features
# ```

"""
**Step 2: 更新 requirements.txt**

添加:
```txt
scikit-learn>=1.3.0
```

**Step 3: 提交**

```bash
git add app/services/similarity_service.py requirements.txt
git commit -m "feat: 添加相似度服务"
```
"""

# === Task 12: 相似度 API ===

"""
**Files:**
- Create: `app/api/similarity.py`
- Modify: `app/main.py`
"""

# ```python
# app/api/similarity.py
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import get_db
from app.models.schemas import GroupType
from app.services.similarity_service import SimilarityService

router = APIRouter(prefix="/api/similarity", tags=["相似度"])


class ExtractRequest(BaseModel):
    image_id: int


class BatchExtractRequest(BaseModel):
    group_type: GroupType
    group_id: str


class CompareRequest(BaseModel):
    image_id_1: int
    image_id_2: int


class SearchRequest(BaseModel):
    image_id: int
    top_k: int = 10
    group_type: Optional[GroupType] = None
    group_id: Optional[str] = None


class OutliersRequest(BaseModel):
    group_type: GroupType
    group_id: str
    threshold: float = 0.3


def get_service(db: AsyncSession = Depends(get_db)) -> SimilarityService:
    return SimilarityService(db)


@router.post("/extract")
async def extract_features(
    request: ExtractRequest,
    service: SimilarityService = Depends(get_service),
):
    """提取单张图片特征"""
    try:
        return await service.extract_features(request.image_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/batch")
async def batch_extract(
    request: BatchExtractRequest,
    service: SimilarityService = Depends(get_service),
):
    """批量提取特征"""
    return await service.extract_batch(request.group_type, request.group_id)


@router.post("/compare")
async def compare_images(
    request: CompareRequest,
    service: SimilarityService = Depends(get_service),
):
    """比较两张图片相似度"""
    try:
        return await service.compare(request.image_id_1, request.image_id_2)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/search")
async def search_similar(
    request: SearchRequest,
    service: SimilarityService = Depends(get_service),
):
    """搜索相似图片"""
    try:
        return await service.search_similar(
            request.image_id,
            request.top_k,
            request.group_type,
            request.group_id,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.get("/clusters/{group_type}/{group_id}")
async def get_clusters(
    group_type: GroupType,
    group_id: str,
    n_clusters: int = 3,
    service: SimilarityService = Depends(get_service),
):
    """获取聚类结果"""
    return await service.cluster(group_type, group_id, n_clusters)


@router.post("/outliers")
async def detect_outliers(
    request: OutliersRequest,
    service: SimilarityService = Depends(get_service),
):
    """检测异常样本"""
    return await service.detect_outliers(
        request.group_type,
        request.group_id,
        request.threshold,
    )
# ```

"""
**Step 2: 更新 app/main.py**

添加:
```python
from app.api import data, similarity

app.include_router(data.router)
app.include_router(similarity.router)
```

**Step 3: 提交**

```bash
git add app/api/similarity.py app/main.py
git commit -m "feat: 添加相似度API"
```
"""

# === Task 13: 训练服务 ===

"""
**Files:**
- Create: `app/services/train_service.py`
"""

# ```python
import asyncio
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db_models import TrainTask, ModelRecord, ImageRecord
from app.models.schemas import GroupType
from app.core.augmentations import balance_dataset
from app.config import settings
from app.utils.logger import logger


class TrainService:
    """模型训练服务"""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def start_training(
        self,
        group_type: GroupType,
        group_id: str,
        train_batches: list[str],
        config: Optional[Dict[str, Any]] = None,
    ) -> str:
        """启动训练任务"""
        # 生成任务ID
        task_id = str(uuid.uuid4())[:8]

        # 合并配置
        train_config = {
            "model": config.get("model", "yolov8n-cls") if config else "yolov8n-cls",
            "epochs": config.get("epochs", settings.default_epochs) if config else settings.default_epochs,
            "batch_size": config.get("batch_size", settings.default_batch_size) if config else settings.default_batch_size,
            "img_size": settings.img_size,
            "auto_balance": config.get("auto_balance", True) if config else True,
            "train_batches": train_batches,
        }

        # 创建任务记录
        task = TrainTask(
            task_id=task_id,
            group_type=group_type.value,
            group_id=group_id,
            status="pending",
            config=json.dumps(train_config),
        )
        self.db.add(task)
        await self.db.commit()

        # 异步执行训练
        asyncio.create_task(self._run_training(task_id))

        return task_id

    async def _run_training(self, task_id: str):
        """执行训练（后台任务）"""
        # 获取任务
        stmt = select(TrainTask).where(TrainTask.task_id == task_id)
        result = await self.db.execute(stmt)
        task = result.scalar_one_or_none()

        if not task:
            return

        try:
            # 更新状态
            task.status = "running"
            task.started_at = datetime.now()
            await self.db.commit()

            config = json.loads(task.config)
            group_type = GroupType(task.group_type)
            group_id = task.group_id

            # 准备数据
            data_dir = await self._prepare_training_data(
                group_type, group_id, config["train_batches"], config["auto_balance"]
            )

            # 执行训练
            model_path, metrics = await self._train_model(
                data_dir, task_id, config
            )

            # 保存模型记录
            version = "0.0.1"  # TODO: 版本管理
            model_record = ModelRecord(
                group_type=task.group_type,
                group_id=task.group_id,
                version=version,
                file_path=str(model_path),
                config=json.dumps(config),
                metrics=json.dumps(metrics),
                accuracy=metrics.get("accuracy"),
            )
            self.db.add(model_record)

            # 更新任务状态
            task.status = "completed"
            task.model_id = model_record.id
            task.completed_at = datetime.now()
            await self.db.commit()

            logger.info(f"训练完成: {task_id}")

        except Exception as e:
            task.status = "failed"
            task.error_message = str(e)
            task.completed_at = datetime.now()
            await self.db.commit()
            logger.error(f"训练失败: {task_id}, {str(e)}")

    async def _prepare_training_data(
        self,
        group_type: GroupType,
        group_id: str,
        train_batches: list[str],
        auto_balance: bool,
    ) -> Path:
        """准备训练数据"""
        from ultralytics import YOLO

        # 构建数据目录
        if group_type == GroupType.POINT:
            base_dir = settings.data_dir / "by_point" / group_id
        else:
            base_dir = settings.data_dir / "by_part" / group_id

        train_dir = base_dir / "train"
        prepared_dir = base_dir / "prepared"

        # 创建YOLO格式目录
        dataset_dir = prepared_dir / "dataset"
        train_ok_dir = dataset_dir / "train" / "OK"
        train_ng_dir = dataset_dir / "train" / "NG"
        val_ok_dir = dataset_dir / "val" / "OK"
        val_ng_dir = dataset_dir / "val" / "NG"

        for d in [train_ok_dir, train_ng_dir, val_ok_dir, val_ng_dir]:
            d.mkdir(parents=True, exist_ok=True)

        # 复制数据
        import shutil

        all_ok = []
        all_ng = []

        for batch in train_batches:
            batch_dir = train_dir / batch
            ok_dir = batch_dir / "OK"
            ng_dir = batch_dir / "NG"

            if ok_dir.exists():
                all_ok.extend(list(ok_dir.glob("*.jpg")) + list(ok_dir.glob("*.png")))
            if ng_dir.exists():
                all_ng.extend(list(ng_dir.glob("*.jpg")) + list(ng_dir.glob("*.png")))

        # 划分训练/验证集
        val_ratio = 0.2
        val_ok_count = int(len(all_ok) * val_ratio)
        val_ng_count = int(len(all_ng) * val_ratio)

        # 复制验证集
        for img in all_ok[:val_ok_count]:
            shutil.copy(img, val_ok_dir / img.name)
        for img in all_ng[:val_ng_count]:
            shutil.copy(img, val_ng_dir / img.name)

        # 复制训练集
        for img in all_ok[val_ok_count:]:
            shutil.copy(img, train_ok_dir / img.name)
        for img in all_ng[val_ng_count:]:
            shutil.copy(img, train_ng_dir / img.name)

        # 数据平衡
        if auto_balance:
            balance_dataset(
                dataset_dir / "train",
                dataset_dir / "train_balanced",
                target_ratio=0.2,
            )
            # 替换原训练数据
            shutil.rmtree(dataset_dir / "train")
            shutil.move(dataset_dir / "train_balanced", dataset_dir / "train")

        return dataset_dir

    async def _train_model(
        self,
        data_dir: Path,
        task_id: str,
        config: Dict[str, Any],
    ) -> tuple[Path, Dict[str, float]]:
        """执行模型训练"""
        from ultralytics import YOLO

        # 加载基础模型
        model = YOLO(f"{config['model']}.pt")

        # 训练
        results = model.train(
            data=str(data_dir),
            epochs=config["epochs"],
            imgsz=config["img_size"],
            batch=config["batch_size"],
            project=str(settings.data_dir / "runs"),
            name=task_id,
            exist_ok=True,
        )

        # 获取最佳模型路径
        model_path = Path(results.save_dir) / "weights" / "best.pt"

        # 获取指标
        metrics = {
            "accuracy": float(results.results_dict.get("accuracy", 0)),
            "precision": float(results.results_dict.get("precision", 0)),
            "recall": float(results.results_dict.get("recall", 0)),
        }

        return model_path, metrics

    async def get_status(self, task_id: str) -> dict:
        """获取训练状态"""
        stmt = select(TrainTask).where(TrainTask.task_id == task_id)
        result = await self.db.execute(stmt)
        task = result.scalar_one_or_none()

        if not task:
            raise ValueError(f"任务不存在: {task_id}")

        return {
            "task_id": task.task_id,
            "status": task.status,
            "progress": task.progress,
            "error_message": task.error_message,
            "created_at": task.created_at,
            "started_at": task.started_at,
            "completed_at": task.completed_at,
        }

    async def stop_training(self, task_id: str) -> bool:
        """停止训练"""
        # TODO: 实现训练中断
        stmt = select(TrainTask).where(TrainTask.task_id == task_id)
        result = await self.db.execute(stmt)
        task = result.scalar_one_or_none()

        if task and task.status == "running":
            task.status = "stopped"
            task.completed_at = datetime.now()
            await self.db.commit()
            return True
        return False

    async def get_logs(self, task_id: str) -> str:
        """获取训练日志"""
        # TODO: 从文件读取日志
        stmt = select(TrainTask).where(TrainTask.task_id == task_id)
        result = await self.db.execute(stmt)
        task = result.scalar_one_or_none()

        if not task:
            raise ValueError(f"任务不存在: {task_id}")

        return task.logs or ""

    async def get_metrics(self, task_id: str) -> dict:
        """获取训练指标"""
        stmt = select(TrainTask).where(TrainTask.task_id == task_id)
        result = await self.db.execute(stmt)
        task = result.scalar_one_or_none()

        if not task:
            raise ValueError(f"任务不存在: {task_id}")

        if task.status != "completed":
            return {"message": "训练未完成"}

        # 获取模型指标
        model_stmt = select(ModelRecord).where(ModelRecord.id == task.model_id)
        model_result = await self.db.execute(model_stmt)
        model = model_result.scalar_one_or_none()

        if model:
            return json.loads(model.metrics)

        return {}
# ```

"""
**Step 2: 提交**

```bash
git add app/services/train_service.py
git commit -m "feat: 添加训练服务"
```
"""

# === Task 14: 训练 API ===

"""
**Files:**
- Create: `app/api/train.py`
- Modify: `app/main.py`
"""

# ```python
# app/api/train.py
from typing import Optional, List
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import get_db
from app.models.schemas import GroupType
from app.services.train_service import TrainService

router = APIRouter(prefix="/api/train", tags=["模型训练"])


class TrainStartRequest(BaseModel):
    group_type: GroupType
    group_id: str
    train_batches: List[str]
    epochs: Optional[int] = 50
    batch_size: Optional[int] = 32
    auto_balance: Optional[bool] = True


def get_service(db: AsyncSession = Depends(get_db)) -> TrainService:
    return TrainService(db)


@router.post("/start")
async def start_training(
    request: TrainStartRequest,
    service: TrainService = Depends(get_service),
):
    """启动训练任务"""
    config = {
        "epochs": request.epochs,
        "batch_size": request.batch_size,
        "auto_balance": request.auto_balance,
    }
    task_id = await service.start_training(
        request.group_type,
        request.group_id,
        request.train_batches,
        config,
    )
    return {"task_id": task_id, "message": "训练任务已启动"}


@router.get("/status/{task_id}")
async def get_status(
    task_id: str,
    service: TrainService = Depends(get_service),
):
    """查询训练状态"""
    try:
        return await service.get_status(task_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.get("/logs/{task_id}")
async def get_logs(
    task_id: str,
    service: TrainService = Depends(get_service),
):
    """获取训练日志"""
    try:
        logs = await service.get_logs(task_id)
        return {"task_id": task_id, "logs": logs}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/stop/{task_id}")
async def stop_training(
    task_id: str,
    service: TrainService = Depends(get_service),
):
    """停止训练"""
    success = await service.stop_training(task_id)
    if success:
        return {"message": "训练已停止"}
    raise HTTPException(status_code=400, detail="无法停止训练")


@router.get("/metrics/{task_id}")
async def get_metrics(
    task_id: str,
    service: TrainService = Depends(get_service),
):
    """获取训练指标"""
    try:
        return await service.get_metrics(task_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
# ```

"""
**Step 2: 更新 app/main.py**

```python
from app.api import data, similarity, train

app.include_router(data.router)
app.include_router(similarity.router)
app.include_router(train.router)
```

**Step 3: 提交**

```bash
git add app/api/train.py app/main.py
git commit -m "feat: 添加训练API"
```
"""

# === Task 15: 推理服务 ===

"""
**Files:**
- Create: `app/services/infer_service.py`
"""

# ```python
from pathlib import Path
from typing import Optional, List, Dict, Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db_models import ModelRecord, ImageRecord
from app.models.schemas import GroupType
from app.core.classifier import get_model_manager
from app.core.feature_extractor import get_extractor
from app.config import settings
from app.utils.logger import logger


class InferService:
    """推理服务"""

    def __init__(self, db: AsyncSession):
        self.db = db
        self.model_manager = get_model_manager(settings.max_gpu_models)
        self.extractor = get_extractor()

    async def predict(
        self,
        image_path: str,
        group_type: GroupType,
        group_id: str,
        include_similar: bool = False,
    ) -> Dict[str, Any]:
        """单张图片推理"""
        # 获取模型路径
        model_record = await self._get_active_model(group_type, group_id)

        if not model_record:
            raise ValueError(f"未找到模型: {group_type}/{group_id}")

        # 加载模型并推理
        classifier = self.model_manager.get_model(
            group_type.value,
            group_id,
            model_record.file_path,
        )

        result = classifier.predict(image_path)

        # 添加模型信息
        result["model_version"] = model_record.version
        result["group_type"] = group_type.value
        result["group_id"] = group_id

        # 添加相似案例
        if include_similar:
            # 获取图片记录
            filename = Path(image_path).name
            stmt = select(ImageRecord).where(ImageRecord.filename == filename)
            img_record = await self.db.execute(stmt)
            img_record = img_record.scalar_one_or_none()

            if img_record and img_record.feature_vector:
                import json
                import numpy as np
                from app.core.feature_extractor import FeatureExtractor

                query_vec = np.array(json.loads(img_record.feature_vector))

                # 查找相似图片
                similar_stmt = (
                    select(ImageRecord)
                    .where(
                        ImageRecord.group_type == group_type.value,
                        ImageRecord.group_id == group_id,
                        ImageRecord.feature_vector.isnot(None),
                    )
                    .limit(5)
                )
                similar_result = await self.db.execute(similar_stmt)
                similar_records = similar_result.scalars().all()

                similar_cases = []
                for r in similar_records:
                    if r.id == img_record.id:
                        continue
                    vec = np.array(json.loads(r.feature_vector))
                    sim = FeatureExtractor.cosine_similarity(query_vec, vec)
                    similar_cases.append({
                        "image": r.filename,
                        "label": r.label,
                        "similarity": round(sim, 4),
                    })

                similar_cases.sort(key=lambda x: x["similarity"], reverse=True)
                result["similar_cases"] = similar_cases[:3]

        return result

    async def predict_batch(
        self,
        image_paths: List[str],
        group_type: GroupType,
        group_id: str,
    ) -> List[Dict[str, Any]]:
        """批量推理"""
        results = []
        for path in image_paths:
            try:
                result = await self.predict(path, group_type, group_id)
                results.append(result)
            except Exception as e:
                results.append({
                    "image_path": path,
                    "error": str(e),
                })
        return results

    async def list_models(self) -> List[Dict[str, Any]]:
        """列出所有可用模型"""
        stmt = select(ModelRecord).where(ModelRecord.is_active == 1)
        result = await self.db.execute(stmt)
        records = result.scalars().all()

        return [
            {
                "id": r.id,
                "group_type": r.group_type,
                "group_id": r.group_id,
                "version": r.version,
                "accuracy": r.accuracy,
                "created_at": r.created_at,
            }
            for r in records
        ]

    async def get_model_info(
        self,
        group_type: GroupType,
        group_id: str,
    ) -> Optional[Dict[str, Any]]:
        """获取指定组的模型信息"""
        record = await self._get_active_model(group_type, group_id)

        if not record:
            return None

        import json
        return {
            "group_type": record.group_type,
            "group_id": record.group_id,
            "version": record.version,
            "file_path": record.file_path,
            "config": json.loads(record.config) if record.config else {},
            "metrics": json.loads(record.metrics) if record.metrics else {},
            "accuracy": record.accuracy,
            "created_at": record.created_at,
        }

    async def load_model(
        self,
        group_type: GroupType,
        group_id: str,
    ) -> bool:
        """预加载模型到GPU"""
        record = await self._get_active_model(group_type, group_id)

        if not record:
            return False

        self.model_manager.get_model(
            group_type.value,
            group_id,
            record.file_path,
        )
        return True

    async def unload_model(
        self,
        group_type: GroupType,
        group_id: str,
    ) -> bool:
        """卸载模型释放显存"""
        return self.model_manager.unload_model(group_type.value, group_id)

    async def _get_active_model(
        self,
        group_type: GroupType,
        group_id: str,
    ) -> Optional[ModelRecord]:
        """获取激活的模型"""
        stmt = (
            select(ModelRecord)
            .where(
                ModelRecord.group_type == group_type.value,
                ModelRecord.group_id == group_id,
                ModelRecord.is_active == 1,
            )
            .order_by(ModelRecord.created_at.desc())
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()
# ```

"""
**Step 2: 提交**

```bash
git add app/services/infer_service.py
git commit -m "feat: 添加推理服务"
```
"""

# === Task 16: 推理 API ===

"""
**Files:**
- Create: `app/api/infer.py`
- Modify: `app/main.py`
"""

# ```python
# app/api/infer.py
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import get_db
from app.models.schemas import GroupType
from app.services.infer_service import InferService

router = APIRouter(prefix="/api/infer", tags=["模型推理"])


class PredictRequest(BaseModel):
    image_path: str
    group_type: GroupType
    group_id: str
    include_similar: Optional[bool] = False


class BatchPredictRequest(BaseModel):
    image_paths: List[str]
    group_type: GroupType
    group_id: str


class LoadModelRequest(BaseModel):
    group_type: GroupType
    group_id: str


def get_service(db: AsyncSession = Depends(get_db)) -> InferService:
    return InferService(db)


@router.post("/predict")
async def predict(
    request: PredictRequest,
    service: InferService = Depends(get_service),
):
    """单张图片推理"""
    try:
        return await service.predict(
            request.image_path,
            request.group_type,
            request.group_id,
            request.include_similar,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/batch")
async def batch_predict(
    request: BatchPredictRequest,
    service: InferService = Depends(get_service),
):
    """批量推理"""
    return await service.predict_batch(
        request.image_paths,
        request.group_type,
        request.group_id,
    )


@router.get("/models")
async def list_models(
    service: InferService = Depends(get_service),
):
    """列出可用模型"""
    return await service.list_models()


@router.get("/models/{group_type}/{group_id}")
async def get_model_info(
    group_type: GroupType,
    group_id: str,
    service: InferService = Depends(get_service),
):
    """获取指定组的模型信息"""
    result = await service.get_model_info(group_type, group_id)
    if not result:
        raise HTTPException(status_code=404, detail="模型不存在")
    return result


@router.post("/models/load")
async def load_model(
    request: LoadModelRequest,
    service: InferService = Depends(get_service),
):
    """预加载模型"""
    success = await service.load_model(request.group_type, request.group_id)
    if success:
        return {"message": "模型加载成功"}
    raise HTTPException(status_code=404, detail="模型不存在")


@router.post("/models/unload")
async def unload_model(
    request: LoadModelRequest,
    service: InferService = Depends(get_service),
):
    """卸载模型"""
    success = await service.unload_model(request.group_type, request.group_id)
    if success:
        return {"message": "模型已卸载"}
    return {"message": "模型未加载"}
# ```

"""
**Step 2: 更新 app/main.py**

```python
from app.api import data, similarity, train, infer

app.include_router(data.router)
app.include_router(similarity.router)
app.include_router(train.router)
app.include_router(infer.router)
```

**Step 3: 提交**

```bash
git add app/api/infer.py app/main.py
git commit -m "feat: 添加推理API"
```
"""

# === Task 17: Docker配置 ===

"""
**Files:**
- Create: `Dockerfile`
- Create: `docker-compose.yml`
"""

# ```dockerfile
# Dockerfile
FROM python:3.10-slim

WORKDIR /app

# 安装系统依赖
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 复制依赖文件
COPY requirements.txt .

# 安装Python依赖
RUN pip install --no-cache-dir -r requirements.txt

# 复制应用代码
COPY app/ ./app/

# 暴露端口
EXPOSE 8000

# 启动命令
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
# ```

# ```yaml
# docker-compose.yml
version: '3.8'

services:
  api:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./data:/data
    environment:
      - DATA_DIR=/data
      - DATABASE_URL=sqlite+aiosqlite:///data/metadata.db
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    restart: unless-stopped
# ```

"""
**Step 2: 提交**

```bash
git add Dockerfile docker-compose.yml
git commit -m "feat: 添加Docker配置"
```
"""

# === Task 18: 集成测试 ===

"""
**Files:**
- Create: `tests/test_api.py`
"""

# ```python
import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


class TestHealthAPI:
    """健康检查API测试"""

    def test_health_check(self):
        """测试健康检查"""
        response = client.get("/api/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"

    def test_gpu_status(self):
        """测试GPU状态"""
        response = client.get("/api/system/gpu")
        assert response.status_code == 200
        data = response.json()
        assert "cuda_available" in data


class TestDataAPI:
    """数据API测试"""

    def test_list_images_empty(self):
        """测试空图片列表"""
        response = client.get("/api/data/images")
        assert response.status_code == 200
        data = response.json()
        assert "total" in data
        assert "items" in data
# ```

"""
**Step 2: 运行测试**

```bash
python -m pytest tests/ -v
```

**Step 3: 提交**

```bash
git add tests/test_api.py
git commit -m "test: 添加集成测试"
```
"""

# === Task 19: README文档 ===

"""
**Files:**
- Create: `README.md`
"""

# ```markdown
# SMT AOI AI复检系统

基于YOLO的SMT产线AOI图片AI复检系统。

## 功能特性

- 数据管理: 扫描、解析、分类NG图片
- 相似度分析: 特征提取、相似度评分、聚类、异常检测
- 模型训练: 按点位/料号训练分类模型，自动处理类别不平衡
- 模型推理: 单张/批量推理，模型热加载

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 启动服务

```bash
uvicorn app.main:app --reload
```

### Docker部署

```bash
docker-compose up -d
```

## API文档

启动后访问: http://localhost:8000/docs

## 目录结构

```
/data/
├── by_point/          # 按点位组织
│   └── P080/
│       ├── train/     # 训练数据
│       └── models/    # 模型文件
├── by_part/           # 按料号组织
└── metadata.db        # 元数据库
```

## 文件名格式

```
S00051_P080_XH_OK_L87_051-005458-00-TOP-V01.jpg
```

| 字段 | 说明 |
|------|------|
| S00051 | 机台编号 |
| P080 | 点位编号 |
| XH | 缺陷类型(虚焊) |
| OK | 人工复检结果 |
| L87 | 料号 |
# ```

"""
**Step 2: 提交**

```bash
git add README.md
git commit -m "docs: 添加README"
```
"""

# === Task 20: 最终验证 ===

"""
**Step 1: 运行完整测试套件**

```bash
python -m pytest tests/ -v --cov=app
```

**Step 2: 启动服务验证**

```bash
uvicorn app.main:app --reload
```

访问 http://localhost:8000/docs 确认所有API可用

**Step 3: 最终提交**

```bash
git add .
git commit -m "feat: SMT AOI AI复检系统完成"
```
"""

---

## 实现计划总结

| Phase | Tasks | 说明 |
|-------|-------|------|
| Phase 1 | Task 1-3 | 项目初始化、数据模型 |
| Phase 2 | Task 4-5 | 工具模块（解析器、日志） |
| Phase 3 | Task 6-7 | 数据管理模块 |
| Phase 4 | Task 8-9 | 核心模块（特征提取、分类器） |
| Phase 5 | Task 10-12 | 相似度模块 |
| Phase 6 | Task 13-14 | 训练模块 |
| Phase 7 | Task 15-16 | 推理模块 |
| Phase 8 | Task 17-20 | 部署和验证 |

---

**Plan complete and saved to `docs/plans/2026-03-27-smt-aoi-recheck-impl.md`.**

# SMT AOI 复检系统重构 - 实现计划

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 重构系统为松耦合架构，去掉图片名称解析逻辑，支持模型版本管理和热切换部署

**Architecture:** 模型（Model）成为核心实体，显式创建和管理。图片由调用者提供标签，支持版本化和热切换推理。

**Tech Stack:** FastAPI, SQLAlchemy async, YOLOv8-classification, SQLite

---

## Task 1: 重构数据库模型

**Files:**
- Modify: `app/models/db_models.py`
- Modify: `app/models/schemas.py`

**Step 1: 创建新的 Model 表**

在 `app/models/db_models.py` 中添加新的 Model 表：

```python
class Model(Base):
    """模型表"""
    __tablename__ = "models_new"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(100), nullable=False, unique=True)  # 模型名称，如 "P080"
    type = Column(String(20), nullable=False)  # "point" | "part"
    active_version_id = Column(Integer, ForeignKey("model_versions.id"), nullable=True)
    created_at = Column(DateTime, default=datetime.now)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)
```

**Step 2: 创建 ModelVersion 表**

```python
class ModelVersion(Base):
    """模型版本表"""
    __tablename__ = "model_versions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_id = Column(Integer, ForeignKey("models_new.id"), nullable=False)
    version = Column(Integer, nullable=False)  # 1, 2, 3...
    status = Column(String(20), default="training")  # training, completed, failed
    file_path = Column(String(500), nullable=True)
    metrics = Column(Text)  # JSON
    is_loaded = Column(Integer, default=0)  # 是否在GPU中
    trained_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.now)
```

**Step 3: 创建新的 Image 表**

```python
class ImageRecordNew(Base):
    """图片记录表（简化版）"""
    __tablename__ = "images_new"

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_id = Column(Integer, ForeignKey("models_new.id"), nullable=False)
    file_path = Column(String(500), nullable=False)
    label = Column(String(10), nullable=False)  # OK, NG, NA
    batch_id = Column(String(100), nullable=False, index=True)
    feature_vector = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.now)
```

**Step 4: 创建新的 TrainingTask 表**

```python
class TrainingTaskNew(Base):
    """训练任务表"""
    __tablename__ = "train_tasks_new"

    id = Column(Integer, primary_key=True, autoincrement=True)
    task_id = Column(String(50), unique=True, nullable=False)
    model_id = Column(Integer, ForeignKey("models_new.id"), nullable=False)
    target_version = Column(Integer, nullable=False)
    batch_ids = Column(Text, nullable=False)  # JSON list
    status = Column(String(20), default="pending")
    progress = Column(Integer, default=0)
    error_message = Column(Text)
    config = Column(Text)
    created_at = Column(DateTime, default=datetime.now)
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
```

**Step 5: 更新 schemas.py**

```python
class ModelType(str, Enum):
    """模型类型"""
    POINT = "point"
    PART = "part"


class LabelType(str, Enum):
    """标签类型"""
    OK = "OK"
    NG = "NG"
    NA = "NA"


class ModelCreate(BaseModel):
    """创建模型请求"""
    name: str
    type: ModelType


class ModelResponse(BaseModel):
    """模型响应"""
    id: int
    name: str
    type: str
    active_version_id: Optional[int]
    created_at: datetime

    class Config:
        from_attributes = True


class ImageImportItem(BaseModel):
    """单个图片导入项"""
    path: str
    label: LabelType


class ImageImportRequest(BaseModel):
    """批量导入图片请求"""
    model_id: int
    batch_id: str
    images: List[ImageImportItem]


class TrainStartRequestNew(BaseModel):
    """启动训练请求"""
    model_id: int
    batch_ids: List[str]
    epochs: Optional[int] = 50
    batch_size: Optional[int] = 32


class PredictRequestNew(BaseModel):
    """推理请求"""
    model_id: int
    image_path: str
    include_similar: Optional[bool] = False


class VersionLoadRequest(BaseModel):
    """版本操作请求"""
    version_id: int
```

**Step 6: Commit**

```bash
git add app/models/db_models.py app/models/schemas.py
git commit -m "refactor: 添加新的数据库模型（Model, ModelVersion, Image, TrainingTask）"
```

---

## Task 2: 创建 ModelService

**Files:**
- Create: `app/services/model_service.py`

**Step 1: 创建 ModelService 类**

```python
from typing import Optional, List
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models.db_models import Model, ModelVersion
from app.models.schemas import ModelType, ModelCreate, ModelResponse


class ModelService:
    """模型管理服务"""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def create_model(self, name: str, model_type: ModelType) -> Model:
        """创建模型"""
        # 检查名称是否已存在
        existing = await self.get_by_name(name)
        if existing:
            raise ValueError(f"模型名称已存在: {name}")

        model = Model(
            name=name,
            type=model_type.value,
        )
        self.db.add(model)
        await self.db.commit()
        await self.db.refresh(model)
        return model

    async def get_by_name(self, name: str) -> Optional[Model]:
        """根据名称获取模型"""
        stmt = select(Model).where(Model.name == name)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_id(self, model_id: int) -> Optional[Model]:
        """根据ID获取模型"""
        stmt = select(Model).where(Model.id == model_id)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def list_models(self) -> List[Model]:
        """列出所有模型"""
        stmt = select(Model).order_by(Model.created_at.desc())
        result = await self.db.execute(stmt)
        return list(result.scalars().all())

    async def delete_model(self, model_id: int) -> bool:
        """删除模型（需无激活版本）"""
        model = await self.get_by_id(model_id)
        if not model:
            return False

        if model.active_version_id is not None:
            raise ValueError("无法删除有激活版本的模型，请先卸载版本")

        await self.db.delete(model)
        await self.db.commit()
        return True

    async def set_active_version(self, model_id: int, version_id: int) -> bool:
        """设置激活版本"""
        model = await self.get_by_id(model_id)
        if not model:
            return False

        model.active_version_id = version_id
        await self.db.commit()
        return True

    async def clear_active_version(self, model_id: int) -> bool:
        """清除激活版本"""
        model = await self.get_by_id(model_id)
        if not model:
            return False

        model.active_version_id = None
        await self.db.commit()
        return True
```

**Step 2: Commit**

```bash
git add app/services/model_service.py
git commit -m "feat: 添加 ModelService 模型管理服务"
```

---

## Task 3: 创建 VersionService

**Files:**
- Create: `app/services/version_service.py`

**Step 1: 创建 VersionService 类**

```python
import json
from typing import Optional, List, Dict, Any
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db_models import Model, ModelVersion
from app.core.classifier import get_model_manager
from app.config import settings
from app.utils.logger import logger


class VersionService:
    """版本管理服务"""

    def __init__(self, db: AsyncSession):
        self.db = db
        self.model_manager = get_model_manager(settings.max_gpu_models)

    async def create_version(self, model_id: int) -> ModelVersion:
        """创建新版本号"""
        # 获取当前最大版本号
        stmt = (
            select(ModelVersion)
            .where(ModelVersion.model_id == model_id)
            .order_by(ModelVersion.version.desc())
            .limit(1)
        )
        result = await self.db.execute(stmt)
        latest = result.scalar_one_or_none()

        next_version = (latest.version + 1) if latest else 1

        version = ModelVersion(
            model_id=model_id,
            version=next_version,
            status="training",
        )
        self.db.add(version)
        await self.db.commit()
        await self.db.refresh(version)
        return version

    async def get_by_id(self, version_id: int) -> Optional[ModelVersion]:
        """根据ID获取版本"""
        stmt = select(ModelVersion).where(ModelVersion.id == version_id)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def list_versions(self, model_id: int) -> List[ModelVersion]:
        """列出模型所有版本"""
        stmt = (
            select(ModelVersion)
            .where(ModelVersion.model_id == model_id)
            .order_by(ModelVersion.version.desc())
        )
        result = await self.db.execute(stmt)
        return list(result.scalars().all())

    async def complete_version(
        self,
        version_id: int,
        file_path: str,
        metrics: Dict[str, Any]
    ) -> bool:
        """标记版本训练完成"""
        version = await self.get_by_id(version_id)
        if not version:
            return False

        version.status = "completed"
        version.file_path = file_path
        version.metrics = json.dumps(metrics)
        from datetime import datetime
        version.trained_at = datetime.now()
        await self.db.commit()
        return True

    async def fail_version(self, version_id: int, error: str) -> bool:
        """标记版本训练失败"""
        version = await self.get_by_id(version_id)
        if not version:
            return False

        version.status = "failed"
        version.metrics = json.dumps({"error": error})
        await self.db.commit()
        return True

    async def load_version(self, version_id: int) -> bool:
        """加载版本到GPU"""
        version = await self.get_by_id(version_id)
        if not version or version.status != "completed":
            raise ValueError("版本不存在或未完成训练")

        # 获取模型信息
        stmt = select(Model).where(Model.id == version.model_id)
        result = await self.db.execute(stmt)
        model = result.scalar_one_or_none()

        if not model:
            raise ValueError("关联模型不存在")

        # 加载到内存
        self.model_manager.get_model(
            model.name,
            str(version.version),
            version.file_path,
        )

        version.is_loaded = 1
        await self.db.commit()
        logger.info(f"版本已加载: {model.name}/v{version.version}")
        return True

    async def unload_version(self, version_id: int) -> bool:
        """卸载版本释放显存"""
        version = await self.get_by_id(version_id)
        if not version:
            return False

        # 获取模型信息
        stmt = select(Model).where(Model.id == version.model_id)
        result = await self.db.execute(stmt)
        model = result.scalar_one_or_none()

        if model:
            self.model_manager.unload_model(model.name, str(version.version))

        version.is_loaded = 0
        await self.db.commit()
        logger.info(f"版本已卸载: {model.name}/v{version.version}" if model else "版本已卸载")
        return True

    async def activate_version(self, version_id: int) -> bool:
        """激活版本（设为推理用版本）"""
        version = await self.get_by_id(version_id)
        if not version or version.status != "completed":
            raise ValueError("版本不存在或未完成训练")

        if not version.is_loaded:
            raise ValueError("版本未加载，请先加载版本")

        # 更新模型的激活版本
        stmt = select(Model).where(Model.id == version.model_id)
        result = await self.db.execute(stmt)
        model = result.scalar_one_or_none()

        if not model:
            raise ValueError("关联模型不存在")

        model.active_version_id = version_id
        await self.db.commit()
        logger.info(f"版本已激活: {model.name}/v{version.version}")
        return True

    async def delete_version(self, version_id: int) -> bool:
        """删除版本"""
        version = await self.get_by_id(version_id)
        if not version:
            return False

        # 检查是否是激活版本
        stmt = select(Model).where(Model.id == version.model_id)
        result = await self.db.execute(stmt)
        model = result.scalar_one_or_none()

        if model and model.active_version_id == version_id:
            raise ValueError("无法删除激活中的版本")

        # 先卸载
        if version.is_loaded:
            await self.unload_version(version_id)

        await self.db.delete(version)
        await self.db.commit()
        return True
```

**Step 2: Commit**

```bash
git add app/services/version_service.py
git commit -m "feat: 添加 VersionService 版本管理服务"
```

---

## Task 4: 重构 DataService

**Files:**
- Modify: `app/services/data_service.py`

**Step 1: 简化 DataService，移除文件名解析**

```python
import json
from pathlib import Path
from typing import Optional, List
from datetime import datetime

from sqlalchemy import select, func, delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db_models import ImageRecordNew, Model
from app.models.schemas import LabelType
from app.utils.logger import logger


class DataService:
    """数据管理服务"""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def import_images(
        self,
        model_id: int,
        batch_id: str,
        images: List[dict],
    ) -> dict:
        """批量导入图片"""
        # 验证模型存在
        stmt = select(Model).where(Model.id == model_id)
        result = await self.db.execute(stmt)
        model = result.scalar_one_or_none()

        if not model:
            raise ValueError(f"模型不存在: {model_id}")

        imported = 0
        skipped = 0
        errors = []

        for img in images:
            try:
                file_path = img["path"]
                label = img["label"]

                # 检查文件是否存在
                if not Path(file_path).exists():
                    errors.append(f"文件不存在: {file_path}")
                    skipped += 1
                    continue

                # 检查是否已存在（同路径）
                existing = await self._get_by_path(file_path)
                if existing:
                    skipped += 1
                    continue

                # 创建记录
                record = ImageRecordNew(
                    model_id=model_id,
                    file_path=file_path,
                    label=label.value if hasattr(label, 'value') else label,
                    batch_id=batch_id,
                )
                self.db.add(record)
                imported += 1

            except Exception as e:
                errors.append(f"{img.get('path', 'unknown')}: {str(e)}")

        await self.db.commit()
        logger.info(f"导入完成: model_id={model_id}, batch={batch_id}, imported={imported}, skipped={skipped}")

        return {
            "imported": imported,
            "skipped": skipped,
            "errors": errors,
        }

    async def _get_by_path(self, file_path: str) -> Optional[ImageRecordNew]:
        """根据路径获取记录"""
        stmt = select(ImageRecordNew).where(ImageRecordNew.file_path == file_path)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def get_images(
        self,
        model_id: Optional[int] = None,
        label: Optional[LabelType] = None,
        batch_id: Optional[str] = None,
        skip: int = 0,
        limit: int = 100,
    ) -> dict:
        """查询图片列表"""
        stmt = select(ImageRecordNew)

        if model_id:
            stmt = stmt.where(ImageRecordNew.model_id == model_id)
        if label:
            stmt = stmt.where(ImageRecordNew.label == label.value)
        if batch_id:
            stmt = stmt.where(ImageRecordNew.batch_id == batch_id)

        # 统计总数
        count_stmt = select(func.count()).select_from(stmt.subquery())
        total = await self.db.scalar(count_stmt)

        # 分页
        stmt = stmt.offset(skip).limit(limit).order_by(ImageRecordNew.created_at.desc())
        result = await self.db.execute(stmt)
        records = result.scalars().all()

        return {
            "total": total or 0,
            "items": [
                {
                    "id": r.id,
                    "model_id": r.model_id,
                    "file_path": r.file_path,
                    "label": r.label,
                    "batch_id": r.batch_id,
                    "created_at": r.created_at,
                }
                for r in records
            ],
        }

    async def get_batch_ids(self, model_id: int) -> List[str]:
        """获取模型的所有批次ID"""
        stmt = (
            select(ImageRecordNew.batch_id)
            .where(ImageRecordNew.model_id == model_id)
            .distinct()
        )
        result = await self.db.execute(stmt)
        return [row[0] for row in result.all()]

    async def get_stats(self, model_id: int) -> dict:
        """获取统计数据"""
        base_stmt = select(ImageRecordNew).where(ImageRecordNew.model_id == model_id)

        total = await self.db.scalar(
            select(func.count()).select_from(base_stmt.subquery())
        ) or 0

        ok_count = await self.db.scalar(
            select(func.count()).select_from(
                base_stmt.where(ImageRecordNew.label == "OK").subquery()
            )
        ) or 0

        ng_count = await self.db.scalar(
            select(func.count()).select_from(
                base_stmt.where(ImageRecordNew.label == "NG").subquery()
            )
        ) or 0

        na_count = await self.db.scalar(
            select(func.count()).select_from(
                base_stmt.where(ImageRecordNew.label == "NA").subquery()
            )
        ) or 0

        return {
            "model_id": model_id,
            "total": total,
            "ok_count": ok_count,
            "ng_count": ng_count,
            "na_count": na_count,
        }

    async def delete_image(self, image_id: int) -> bool:
        """删除图片记录"""
        stmt = delete(ImageRecordNew).where(ImageRecordNew.id == image_id)
        result = await self.db.execute(stmt)
        await self.db.commit()
        return result.rowcount > 0
```

**Step 2: Commit**

```bash
git add app/services/data_service.py
git commit -m "refactor: 简化 DataService，移除文件名解析逻辑"
```

---

## Task 5: 重构 TrainService

**Files:**
- Modify: `app/services/train_service.py`

**Step 1: 重构 TrainService 使用新模型**

主要修改：
1. 使用 `model_id` 替代 `group_type/group_id`
2. 使用 `batch_ids` 替代 `train_batches`
3. 调用 `VersionService` 创建版本
4. 训练数据从 `ImageRecordNew` 表获取

```python
import asyncio
import json
import uuid
import shutil
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db_models import TrainingTaskNew, ImageRecordNew, Model
from app.services.version_service import VersionService
from app.config import settings
from app.utils.logger import logger, log_training_event

ULTRALYTICS_AVAILABLE = True
try:
    from ultralytics import YOLO
except ImportError:
    ULTRALYTICS_AVAILABLE = False
    logger.warning("ultralytics 未安装，训练功能不可用")


class TrainService:
    """模型训练服务"""

    def __init__(self, db: AsyncSession):
        self.db = db
        self.version_service = VersionService(db)

    async def start_training(
        self,
        model_id: int,
        batch_ids: List[str],
        config: Optional[Dict[str, Any]] = None,
    ) -> str:
        """启动训练任务"""
        if not ULTRALYTICS_AVAILABLE:
            raise RuntimeError("ultralytics 未安装，无法训练")

        # 检查模型是否存在
        model = await self._get_model(model_id)
        if not model:
            raise ValueError(f"模型不存在: {model_id}")

        # 检查是否有正在进行的训练
        running = await self._get_running_task(model_id)
        if running:
            raise ValueError(f"模型已有训练任务进行中: {running.task_id}")

        # 创建新版本
        version = await self.version_service.create_version(model_id)

        # 生成任务ID
        task_id = str(uuid.uuid4())[:8]

        # 合并配置
        train_config = {
            "model": config.get("model", "yolov8n-cls") if config else "yolov8n-cls",
            "epochs": config.get("epochs", settings.default_epochs) if config else settings.default_epochs,
            "batch_size": config.get("batch_size", settings.default_batch_size) if config else settings.default_batch_size,
            "img_size": settings.img_size,
            "batch_ids": batch_ids,
        }

        # 创建任务记录
        task = TrainingTaskNew(
            task_id=task_id,
            model_id=model_id,
            target_version=version.version,
            batch_ids=json.dumps(batch_ids),
            status="pending",
            config=json.dumps(train_config),
        )
        self.db.add(task)
        await self.db.commit()

        # 异步执行训练
        asyncio.create_task(self._run_training(task_id, version.id))

        log_training_event(
            task_id=task_id,
            event="训练任务已启动",
            details={"model_id": model_id, "version": version.version, "batch_ids": batch_ids}
        )

        return task_id

    async def _run_training(self, task_id: str, version_id: int):
        """执行训练（后台任务）"""
        task = await self._get_task(task_id)
        if not task:
            return

        try:
            task.status = "running"
            task.started_at = datetime.now()
            await self.db.commit()

            config = json.loads(task.config)
            model = await self._get_model(task.model_id)

            # 准备数据
            data_dir = await self._prepare_training_data(
                task.model_id,
                json.loads(task.batch_ids),
                model.name,
            )

            # 执行训练
            model_path, metrics = await self._train_model(
                data_dir, task_id, config
            )

            # 标记版本完成
            await self.version_service.complete_version(
                version_id, str(model_path), metrics
            )

            task.status = "completed"
            task.completed_at = datetime.now()
            await self.db.commit()

            log_training_event(task_id=task_id, event="训练完成", details={"version": task.target_version})

        except Exception as e:
            task.status = "failed"
            task.error_message = str(e)
            task.completed_at = datetime.now()
            await self.db.commit()

            await self.version_service.fail_version(version_id, str(e))
            logger.error(f"训练失败: {task_id}, {str(e)}")

    async def _prepare_training_data(
        self,
        model_id: int,
        batch_ids: List[str],
        model_name: str,
    ) -> Path:
        """准备训练数据"""
        # 查询图片
        stmt = select(ImageRecordNew).where(
            ImageRecordNew.model_id == model_id,
            ImageRecordNew.batch_id.in_(batch_ids),
            ImageRecordNew.label.in_(["OK", "NG"]),
        )
        result = await self.db.execute(stmt)
        images = result.scalars().all()

        if not images:
            raise ValueError("没有找到训练数据")

        # 创建数据集目录
        dataset_dir = settings.data_dir / "datasets" / model_name / f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        train_ok_dir = dataset_dir / "train" / "OK"
        train_ng_dir = dataset_dir / "train" / "NG"
        val_ok_dir = dataset_dir / "val" / "OK"
        val_ng_dir = dataset_dir / "val" / "NG"

        for d in [train_ok_dir, train_ng_dir, val_ok_dir, val_ng_dir]:
            d.mkdir(parents=True, exist_ok=True)

        # 分类图片
        ok_images = [img for img in images if img.label == "OK"]
        ng_images = [img for img in images if img.label == "NG"]

        # 划分训练/验证集
        import random
        random.shuffle(ok_images)
        random.shuffle(ng_images)

        val_ratio = 0.2
        val_ok_count = int(len(ok_images) * val_ratio)
        val_ng_count = int(len(ng_images) * val_ratio)

        # 复制文件
        for img in ok_images[:val_ok_count]:
            shutil.copy(img.file_path, val_ok_dir / Path(img.file_path).name)
        for img in ok_images[val_ok_count:]:
            shutil.copy(img.file_path, train_ok_dir / Path(img.file_path).name)
        for img in ng_images[:val_ng_count]:
            shutil.copy(img.file_path, val_ng_dir / Path(img.file_path).name)
        for img in ng_images[val_ng_count:]:
            shutil.copy(img.file_path, train_ng_dir / Path(img.file_path).name)

        return dataset_dir

    async def _train_model(
        self,
        data_dir: Path,
        task_id: str,
        config: Dict[str, Any],
    ) -> tuple[Path, Dict[str, float]]:
        """执行模型训练"""
        model = YOLO(f"{config['model']}.pt")

        results = model.train(
            data=str(data_dir),
            epochs=config["epochs"],
            imgsz=config["img_size"],
            batch=config["batch_size"],
            project=str(settings.data_dir / "runs"),
            name=task_id,
            exist_ok=True,
        )

        model_path = Path(results.save_dir) / "weights" / "best.pt"
        metrics = {"accuracy": float(getattr(results, "top1", 0) or 0)}

        return model_path, metrics

    async def _get_model(self, model_id: int) -> Optional[Model]:
        stmt = select(Model).where(Model.id == model_id)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def _get_task(self, task_id: str) -> Optional[TrainingTaskNew]:
        stmt = select(TrainingTaskNew).where(TrainingTaskNew.task_id == task_id)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def _get_running_task(self, model_id: int) -> Optional[TrainingTaskNew]:
        stmt = select(TrainingTaskNew).where(
            TrainingTaskNew.model_id == model_id,
            TrainingTaskNew.status.in_(["pending", "running"]),
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def get_status(self, task_id: str) -> dict:
        task = await self._get_task(task_id)
        if not task:
            raise ValueError(f"任务不存在: {task_id}")

        return {
            "task_id": task.task_id,
            "model_id": task.model_id,
            "target_version": task.target_version,
            "status": task.status,
            "progress": task.progress,
            "error_message": task.error_message,
            "created_at": task.created_at,
            "started_at": task.started_at,
            "completed_at": task.completed_at,
        }

    async def stop_training(self, task_id: str) -> bool:
        task = await self._get_task(task_id)
        if task and task.status == "running":
            task.status = "stopped"
            task.completed_at = datetime.now()
            await self.db.commit()
            return True
        return False

    async def list_tasks(
        self,
        model_id: Optional[int] = None,
        status: Optional[str] = None,
        limit: int = 50,
    ) -> List[dict]:
        stmt = select(TrainingTaskNew)

        if model_id:
            stmt = stmt.where(TrainingTaskNew.model_id == model_id)
        if status:
            stmt = stmt.where(TrainingTaskNew.status == status)

        stmt = stmt.order_by(TrainingTaskNew.created_at.desc()).limit(limit)
        result = await self.db.execute(stmt)
        tasks = result.scalars().all()

        return [
            {
                "task_id": t.task_id,
                "model_id": t.model_id,
                "target_version": t.target_version,
                "status": t.status,
                "created_at": t.created_at,
            }
            for t in tasks
        ]
```

**Step 2: Commit**

```bash
git add app/services/train_service.py
git commit -m "refactor: 重构 TrainService 使用新模型架构"
```

---

## Task 6: 重构 InferService

**Files:**
- Modify: `app/services/infer_service.py`

**Step 1: 重构 InferService 支持版本化推理**

```python
from pathlib import Path
from typing import Optional, List, Dict, Any
import time

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db_models import Model, ModelVersion, ImageRecordNew
from app.core.classifier import get_model_manager
from app.config import settings
from app.utils.logger import logger, log_inference_event


class InferService:
    """推理服务"""

    def __init__(self, db: AsyncSession):
        self.db = db
        self.model_manager = get_model_manager(settings.max_gpu_models)

    async def predict(
        self,
        model_id: int,
        image_path: str,
        include_similar: bool = False,
    ) -> Dict[str, Any]:
        """单张图片推理"""
        start_time = time.time()

        # 获取模型和激活版本
        model, version = await self._get_active_version(model_id)

        if not version:
            raise ValueError(f"模型无激活版本，请先激活一个版本: model_id={model_id}")

        if not version.is_loaded:
            raise ValueError(f"版本未加载，请先加载版本: version_id={version.id}")

        # 推理
        classifier = self.model_manager.get_model(
            model.name,
            str(version.version),
            version.file_path,
        )

        result = classifier.predict(image_path)

        duration = (time.time() - start_time) * 1000

        # 添加模型信息
        result["model_id"] = model_id
        result["model_name"] = model.name
        result["version"] = version.version
        result["inference_time_ms"] = round(duration, 2)

        # 记录日志
        log_inference_event(
            group_type=model.type,
            group_id=model.name,
            prediction=result.get("prediction", "unknown"),
            confidence=result.get("confidence", 0),
            duration_ms=duration,
        )

        return result

    async def predict_batch(
        self,
        model_id: int,
        image_paths: List[str],
    ) -> List[Dict[str, Any]]:
        """批量推理"""
        results = []
        for path in image_paths:
            try:
                result = await self.predict(model_id, path)
                results.append(result)
            except Exception as e:
                results.append({
                    "image_path": path,
                    "error": str(e),
                })
        return results

    async def get_infer_status(self, model_id: int) -> Dict[str, Any]:
        """获取模型推理状态"""
        model = await self._get_model(model_id)
        if not model:
            raise ValueError(f"模型不存在: {model_id}")

        active_version = None
        if model.active_version_id:
            stmt = select(ModelVersion).where(ModelVersion.id == model.active_version_id)
            result = await self.db.execute(stmt)
            version = result.scalar_one_or_none()
            if version:
                active_version = {
                    "id": version.id,
                    "version": version.version,
                    "is_loaded": bool(version.is_loaded),
                    "status": version.status,
                }

        return {
            "model_id": model_id,
            "model_name": model.name,
            "model_type": model.type,
            "active_version": active_version,
        }

    async def _get_model(self, model_id: int) -> Optional[Model]:
        stmt = select(Model).where(Model.id == model_id)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def _get_active_version(self, model_id: int) -> tuple[Optional[Model], Optional[ModelVersion]]:
        """获取模型和激活版本"""
        model = await self._get_model(model_id)
        if not model or not model.active_version_id:
            return model, None

        stmt = select(ModelVersion).where(ModelVersion.id == model.active_version_id)
        result = await self.db.execute(stmt)
        version = result.scalar_one_or_none()

        return model, version
```

**Step 2: Commit**

```bash
git add app/services/infer_service.py
git commit -m "refactor: 重构 InferService 支持版本化推理"
```

---

## Task 7: 创建新的 API 路由

**Files:**
- Create: `app/api/models.py`
- Modify: `app/api/data.py`
- Modify: `app/api/train.py`
- Modify: `app/api/infer.py`
- Create: `app/api/versions.py`
- Modify: `app/main.py`

**Step 1: 创建 models.py API**

```python
from typing import List
from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import get_db
from app.models.schemas import ModelType, ModelCreate, ModelResponse
from app.services.model_service import ModelService
from app.utils.logger import logger

router = APIRouter(prefix="/api/models", tags=["模型管理"])


def get_service(db: AsyncSession = Depends(get_db)) -> ModelService:
    return ModelService(db)


@router.post("", response_model=ModelResponse)
async def create_model(
    request: ModelCreate,
    req: Request,
    service: ModelService = Depends(get_service),
):
    """创建模型"""
    client_ip = req.client.host if req.client else "unknown"
    logger.info(f"[API] 创建模型: name={request.name}, type={request.type.value}, client={client_ip}")

    try:
        model = await service.create_model(request.name, request.type)
        return ModelResponse(
            id=model.id,
            name=model.name,
            type=model.type,
            active_version_id=model.active_version_id,
            created_at=model.created_at,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("")
async def list_models(service: ModelService = Depends(get_service)):
    """列出所有模型"""
    models = await service.list_models()
    return [
        {
            "id": m.id,
            "name": m.name,
            "type": m.type,
            "active_version_id": m.active_version_id,
            "created_at": m.created_at,
        }
        for m in models
    ]


@router.get("/{model_id}")
async def get_model(
    model_id: int,
    service: ModelService = Depends(get_service),
):
    """获取模型详情"""
    model = await service.get_by_id(model_id)
    if not model:
        raise HTTPException(status_code=404, detail="模型不存在")

    return {
        "id": model.id,
        "name": model.name,
        "type": model.type,
        "active_version_id": model.active_version_id,
        "created_at": model.created_at,
    }


@router.delete("/{model_id}")
async def delete_model(
    model_id: int,
    req: Request,
    service: ModelService = Depends(get_service),
):
    """删除模型"""
    client_ip = req.client.host if req.client else "unknown"
    logger.info(f"[API] 删除模型: model_id={model_id}, client={client_ip}")

    try:
        success = await service.delete_model(model_id)
        if not success:
            raise HTTPException(status_code=404, detail="模型不存在")
        return {"message": "删除成功"}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
```

**Step 2: 创建 versions.py API**

```python
from typing import List
from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import get_db
from app.services.version_service import VersionService
from app.utils.logger import logger

router = APIRouter(prefix="/api/versions", tags=["版本管理"])


def get_service(db: AsyncSession = Depends(get_db)) -> VersionService:
    return VersionService(db)


@router.post("/{version_id}/load")
async def load_version(
    version_id: int,
    req: Request,
    service: VersionService = Depends(get_service),
):
    """加载版本到GPU"""
    client_ip = req.client.host if req.client else "unknown"
    logger.info(f"[API] 加载版本: version_id={version_id}, client={client_ip}")

    try:
        success = await service.load_version(version_id)
        return {"message": "版本加载成功", "version_id": version_id}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/{version_id}/activate")
async def activate_version(
    version_id: int,
    req: Request,
    service: VersionService = Depends(get_service),
):
    """激活版本（设为推理用版本）"""
    client_ip = req.client.host if req.client else "unknown"
    logger.info(f"[API] 激活版本: version_id={version_id}, client={client_ip}")

    try:
        success = await service.activate_version(version_id)
        return {"message": "版本激活成功", "version_id": version_id}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/{version_id}/unload")
async def unload_version(
    version_id: int,
    req: Request,
    service: VersionService = Depends(get_service),
):
    """卸载版本释放显存"""
    client_ip = req.client.host if req.client else "unknown"
    logger.info(f"[API] 卸载版本: version_id={version_id}, client={client_ip}")

    success = await service.unload_version(version_id)
    return {"message": "版本已卸载", "version_id": version_id}


@router.get("")
async def list_versions(
    model_id: int,
    service: VersionService = Depends(get_service),
):
    """列出模型所有版本"""
    versions = await service.list_versions(model_id)
    return [
        {
            "id": v.id,
            "model_id": v.model_id,
            "version": v.version,
            "status": v.status,
            "is_loaded": bool(v.is_loaded),
            "trained_at": v.trained_at,
        }
        for v in versions
    ]


@router.delete("/{version_id}")
async def delete_version(
    version_id: int,
    req: Request,
    service: VersionService = Depends(get_service),
):
    """删除版本"""
    client_ip = req.client.host if req.client else "unknown"
    logger.info(f"[API] 删除版本: version_id={version_id}, client={client_ip}")

    try:
        success = await service.delete_version(version_id)
        if not success:
            raise HTTPException(status_code=404, detail="版本不存在")
        return {"message": "删除成功"}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
```

**Step 3: 更新 main.py 注册新路由**

```python
# 在 routers 列表中添加
from app.api.models import router as models_router
from app.api.versions import router as versions_router

app.include_router(models_router)
app.include_router(versions_router)
```

**Step 4: Commit**

```bash
git add app/api/models.py app/api/versions.py app/main.py
git commit -m "feat: 添加模型和版本管理 API 路由"
```

---

## Task 8: 更新 data.py 和 train.py API

**Files:**
- Modify: `app/api/data.py`
- Modify: `app/api/train.py`

**Step 1: 更新 data.py**

```python
import time
from pathlib import Path
from typing import Optional, List

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import get_db
from app.models.schemas import LabelType
from app.services.data_service import DataService
from app.utils.logger import logger, log_data_event

router = APIRouter(prefix="/api/images", tags=["数据管理"])


class ImageImportItem(BaseModel):
    path: str
    label: LabelType


class ImageImportRequest(BaseModel):
    model_id: int
    batch_id: str
    images: List[ImageImportItem]


def get_service(db: AsyncSession = Depends(get_db)) -> DataService:
    return DataService(db)


@router.post("/import")
async def import_images(
    request: ImageImportRequest,
    req: Request,
    service: DataService = Depends(get_service),
):
    """批量导入图片"""
    start_time = time.time()
    client_ip = req.client.host if req.client else "unknown"

    logger.info(f"[API] 导入图片: model_id={request.model_id}, batch={request.batch_id}, count={len(request.images)}, client={client_ip}")

    try:
        result = await service.import_images(
            request.model_id,
            request.batch_id,
            [{"path": img.path, "label": img.label} for img in request.images],
        )
        duration = (time.time() - start_time) * 1000

        log_data_event(
            "导入完成",
            count=result["imported"],
            details={
                "batch_id": request.batch_id,
                "skipped": result["skipped"],
                "errors": len(result["errors"]),
                "duration_ms": round(duration, 2),
            }
        )

        result["duration_ms"] = round(duration, 2)
        return result
    except ValueError as e:
        logger.error(f"[API] 导入失败: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))


@router.get("")
async def list_images(
    model_id: Optional[int] = None,
    label: Optional[LabelType] = None,
    batch_id: Optional[str] = None,
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    service: DataService = Depends(get_service),
):
    """查询图片列表"""
    return await service.get_images(
        model_id=model_id,
        label=label,
        batch_id=batch_id,
        skip=skip,
        limit=limit,
    )


@router.get("/batches/{model_id}")
async def list_batches(
    model_id: int,
    service: DataService = Depends(get_service),
):
    """获取模型的所有批次"""
    batches = await service.get_batch_ids(model_id)
    return {"model_id": model_id, "batches": batches}


@router.get("/stats/{model_id}")
async def get_stats(
    model_id: int,
    service: DataService = Depends(get_service),
):
    """获取统计数据"""
    return await service.get_stats(model_id)


@router.delete("/{image_id}")
async def delete_image(
    image_id: int,
    req: Request,
    service: DataService = Depends(get_service),
):
    """删除图片记录"""
    client_ip = req.client.host if req.client else "unknown"
    logger.info(f"[API] 删除图片: image_id={image_id}, client={client_ip}")

    success = await service.delete_image(image_id)
    if not success:
        raise HTTPException(status_code=404, detail="图片不存在")

    log_data_event("删除图片", count=1, details={"image_id": image_id})
    return {"message": "删除成功"}
```

**Step 2: 更新 train.py**

```python
from typing import Optional, List

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import get_db
from app.services.train_service import TrainService
from app.utils.logger import logger, log_training_event

router = APIRouter(prefix="/api/train", tags=["模型训练"])


class TrainStartRequest(BaseModel):
    model_id: int
    batch_ids: List[str]
    epochs: Optional[int] = 50
    batch_size: Optional[int] = 32


def get_service(db: AsyncSession = Depends(get_db)) -> TrainService:
    return TrainService(db)


@router.post("/start")
async def start_training(
    request: TrainStartRequest,
    req: Request,
    service: TrainService = Depends(get_service),
):
    """启动训练任务"""
    client_ip = req.client.host if req.client else "unknown"

    logger.info(
        f"[API] 训练请求: model_id={request.model_id}, "
        f"batches={request.batch_ids}, epochs={request.epochs}, client={client_ip}"
    )

    config = {
        "epochs": request.epochs,
        "batch_size": request.batch_size,
    }

    try:
        task_id = await service.start_training(
            request.model_id,
            request.batch_ids,
            config,
        )

        log_training_event(
            task_id=task_id,
            event="训练任务已启动",
            details={
                "model_id": request.model_id,
                "batch_ids": request.batch_ids,
            }
        )

        return {"task_id": task_id, "message": "训练任务已启动"}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/status/{task_id}")
async def get_status(
    task_id: str,
    service: TrainService = Depends(get_service),
):
    """查询训练状态"""
    try:
        status = await service.get_status(task_id)
        return status
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/stop/{task_id}")
async def stop_training(
    task_id: str,
    req: Request,
    service: TrainService = Depends(get_service),
):
    """停止训练"""
    client_ip = req.client.host if req.client else "unknown"
    logger.info(f"[API] 停止训练: task_id={task_id}, client={client_ip}")

    success = await service.stop_training(task_id)
    if success:
        log_training_event(task_id=task_id, event="训练已停止")
        return {"message": "训练已停止"}
    raise HTTPException(status_code=400, detail="无法停止训练")


@router.get("/tasks")
async def list_tasks(
    model_id: Optional[int] = None,
    status: Optional[str] = None,
    limit: int = 50,
    service: TrainService = Depends(get_service),
):
    """列出训练任务"""
    return await service.list_tasks(
        model_id=model_id,
        status=status,
        limit=limit,
    )
```

**Step 3: Commit**

```bash
git add app/api/data.py app/api/train.py
git commit -m "refactor: 更新 data 和 train API 使用新模型架构"
```

---

## Task 9: 更新 infer.py API

**Files:**
- Modify: `app/api/infer.py`

**Step 1: 更新 infer.py**

```python
import time
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import get_db
from app.services.infer_service import InferService
from app.utils.logger import logger, log_inference_event

router = APIRouter(prefix="/api/infer", tags=["模型推理"])


class PredictRequest(BaseModel):
    model_id: int
    image_path: str
    include_similar: Optional[bool] = False


class BatchPredictRequest(BaseModel):
    model_id: int
    image_paths: List[str]


def get_service(db: AsyncSession = Depends(get_db)) -> InferService:
    return InferService(db)


@router.post("/predict")
async def predict(
    request: PredictRequest,
    req: Request,
    service: InferService = Depends(get_service),
):
    """单张图片推理"""
    start_time = time.time()
    client_ip = req.client.host if req.client else "unknown"
    image_name = Path(request.image_path).name

    logger.info(f"[API] 推理请求: image={image_name}, model_id={request.model_id}, client={client_ip}")

    try:
        result = await service.predict(
            request.model_id,
            request.image_path,
            request.include_similar,
        )

        duration = (time.time() - start_time) * 1000
        result["total_time_ms"] = round(duration, 2)

        return result
    except ValueError as e:
        logger.error(f"[API] 推理失败: {str(e)}")
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/batch")
async def batch_predict(
    request: BatchPredictRequest,
    req: Request,
    service: InferService = Depends(get_service),
):
    """批量推理"""
    start_time = time.time()
    client_ip = req.client.host if req.client else "unknown"

    logger.info(f"[API] 批量推理: count={len(request.image_paths)}, model_id={request.model_id}, client={client_ip}")

    results = await service.predict_batch(
        request.model_id,
        request.image_paths,
    )

    duration = (time.time() - start_time) * 1000
    success_count = sum(1 for r in results if "error" not in r)

    logger.info(f"[API] 批量推理完成: success={success_count}/{len(request.image_paths)}, duration={duration:.2f}ms")

    return {
        "total": len(results),
        "success": success_count,
        "duration_ms": round(duration, 2),
        "results": results,
    }


@router.get("/status/{model_id}")
async def get_infer_status(
    model_id: int,
    service: InferService = Depends(get_service),
):
    """获取模型推理状态"""
    try:
        status = await service.get_infer_status(model_id)
        return status
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
```

**Step 2: Commit**

```bash
git add app/api/infer.py
git commit -m "refactor: 更新 infer API 使用新模型架构"
```

---

## Task 10: 清理旧代码和数据库迁移

**Files:**
- Delete: `app/utils/parser.py` (文件名解析器)
- Modify: `app/models/db_models.py` (重命名旧表)
- Modify: `app/main.py` (更新路由)

**Step 1: 重命名数据库表名**

在 `app/models/db_models.py` 中，将旧的表名保留但标记为废弃：

```python
class ImageRecord(Base):
    """图片记录表（旧版，保留用于数据迁移）"""
    __tablename__ = "images"
    # ... 保持不变


class ModelRecord(Base):
    """模型记录表（旧版，保留用于数据迁移）"""
    __tablename__ = "models"
    # ... 保持不变


class TrainTask(Base):
    """训练任务表（旧版，保留用于数据迁移）"""
    __tablename__ = "train_tasks"
    # ... 保持不变
```

**Step 2: 删除 parser.py**

```bash
rm app/utils/parser.py
```

**Step 3: 更新 main.py 移除旧 API 路由引用**

确保只使用新的 API 路由。

**Step 4: Commit**

```bash
git add -A
git commit -m "refactor: 清理旧代码，标记旧表为废弃"
```

---

## Task 11: 更新 similarity API（可选保留）

**Files:**
- Modify: `app/api/similarity.py`
- Modify: `app/services/similarity_service.py`

**Step 1: 更新 similarity_service.py**

将查询改为基于 `model_id`：

```python
# 将 ImageRecord 改为 ImageRecordNew
# 将 group_type/group_id 改为 model_id
```

**Step 2: 更新 similarity.py API**

```python
# 使用 model_id 替代 group_type/group_id
```

**Step 3: Commit**

```bash
git add app/api/similarity.py app/services/similarity_service.py
git commit -m "refactor: 更新 similarity 服务使用新模型架构"
```

---

## Task 12: 数据库迁移脚本

**Files:**
- Create: `scripts/migrate_db.py`

**Step 1: 创建迁移脚本**

```python
"""
数据库迁移脚本：从旧表结构迁移到新表结构

运行方式：python scripts/migrate_db.py
"""

import asyncio
import json
from pathlib import Path

# 添加项目根目录到 path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from sqlalchemy import text
from app.models.database import engine, async_session


async def migrate():
    """执行迁移"""
    async with engine.begin() as conn:
        # 1. 创建新表
        print("创建新表...")

        await conn.execute(text("""
            CREATE TABLE IF NOT EXISTS models_new (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name VARCHAR(100) NOT NULL UNIQUE,
                type VARCHAR(20) NOT NULL,
                active_version_id INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """))

        await conn.execute(text("""
            CREATE TABLE IF NOT EXISTS model_versions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_id INTEGER NOT NULL,
                version INTEGER NOT NULL,
                status VARCHAR(20) DEFAULT 'training',
                file_path VARCHAR(500),
                metrics TEXT,
                is_loaded INTEGER DEFAULT 0,
                trained_at TIMESTAMP,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (model_id) REFERENCES models_new(id)
            )
        """))

        await conn.execute(text("""
            CREATE TABLE IF NOT EXISTS images_new (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_id INTEGER NOT NULL,
                file_path VARCHAR(500) NOT NULL,
                label VARCHAR(10) NOT NULL,
                batch_id VARCHAR(100) NOT NULL,
                feature_vector TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (model_id) REFERENCES models_new(id)
            )
        """))

        await conn.execute(text("""
            CREATE TABLE IF NOT EXISTS train_tasks_new (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id VARCHAR(50) UNIQUE NOT NULL,
                model_id INTEGER NOT NULL,
                target_version INTEGER NOT NULL,
                batch_ids TEXT NOT NULL,
                status VARCHAR(20) DEFAULT 'pending',
                progress INTEGER DEFAULT 0,
                error_message TEXT,
                config TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                started_at TIMESTAMP,
                completed_at TIMESTAMP,
                FOREIGN KEY (model_id) REFERENCES models_new(id)
            )
        """))

        # 2. 迁移模型数据
        print("迁移模型数据...")

        old_models = await conn.execute(text("SELECT DISTINCT group_type, group_id FROM models"))
        for row in old_models:
            group_type, group_id = row
            await conn.execute(text("""
                INSERT OR IGNORE INTO models_new (name, type)
                VALUES (:name, :type)
            """), {"name": group_id, "type": group_type})

        # 3. 迁移图片数据
        print("迁移图片数据...")

        # 注意：这个迁移需要根据实际情况调整
        # 因为旧表中的数据可能无法完全映射到新表

        print("迁移完成！")
        print("注意：请手动检查数据是否正确迁移")


if __name__ == "__main__":
    asyncio.run(migrate())
```

**Step 2: Commit**

```bash
git add scripts/migrate_db.py
git commit -m "feat: 添加数据库迁移脚本"
```

---

## Task 13: 更新测试和文档

**Files:**
- Update: `README.md`
- Create: `docs/api-new.md`

**Step 1: 更新 README.md**

添加新的 API 使用说明。

**Step 2: 创建 API 文档**

```markdown
# SMT AOI 复检系统 API 文档（v2）

## 快速开始

### 1. 创建模型
POST /api/models
{"name": "P080", "type": "point"}

### 2. 导入数据
POST /api/images/import
{
  "model_id": 1,
  "batch_id": "batch-20260327",
  "images": [
    {"path": "/data/img1.jpg", "label": "OK"},
    {"path": "/data/img2.jpg", "label": "NG"}
  ]
}

### 3. 训练
POST /api/train/start
{"model_id": 1, "batch_ids": ["batch-20260327"]}

### 4. 部署
POST /api/versions/1/load
POST /api/versions/1/activate

### 5. 推理
POST /api/infer/predict
{"model_id": 1, "image_path": "/data/test.jpg"}
```

**Step 3: Commit**

```bash
git add README.md docs/api-new.md
git commit -m "docs: 更新 API 文档"
```

---

## Task 14: 最终集成测试

**Step 1: 启动服务测试**

```bash
# 在本地启动服务
uvicorn app.main:app --reload

# 测试完整流程
# 1. 创建模型
curl -X POST http://localhost:8000/api/models -H "Content-Type: application/json" -d '{"name":"P080","type":"point"}'

# 2. 导入数据
curl -X POST http://localhost:8000/api/images/import -H "Content-Type: application/json" -d '{"model_id":1,"batch_id":"test","images":[{"path":"/data/test.jpg","label":"OK"}]}'

# 3. 检查列表
curl http://localhost:8000/api/models
curl http://localhost:8000/api/images
```

**Step 2: Commit**

```bash
git add -A
git commit -m "chore: 完成重构集成测试"
```

---

## 执行顺序总结

1. **Task 1**: 重构数据库模型
2. **Task 2**: 创建 ModelService
3. **Task 3**: 创建 VersionService
4. **Task 4**: 重构 DataService
5. **Task 5**: 重构 TrainService
6. **Task 6**: 重构 InferService
7. **Task 7**: 创建新的 API 路由（models, versions）
8. **Task 8**: 更新 data.py 和 train.py API
9. **Task 9**: 更新 infer.py API
10. **Task 10**: 清理旧代码
11. **Task 11**: 更新 similarity API（可选）
12. **Task 12**: 数据库迁移脚本
13. **Task 13**: 更新测试和文档
14. **Task 14**: 最终集成测试

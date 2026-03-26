import asyncio
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db_models import TrainTask, ModelRecord
from app.models.schemas import GroupType
from app.config import settings
from app.utils.logger import logger

# 尝试导入ultralytics
ULTRALYTICS_AVAILABLE = True
try:
    from ultralytics import YOLO
except ImportError:
    ULTRALYTICS_AVAILABLE = False
    logger.warning("ultralytics 未安装，训练功能不可用")

# 尝试导入增强模块
try:
    from app.core.augmentations import balance_dataset
    AUGMENTATIONS_AVAILABLE = True
except ImportError:
    AUGMENTATIONS_AVAILABLE = False
    logger.warning("数据增强模块不可用")


class TrainService:
    """模型训练服务"""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def start_training(
        self,
        group_type: GroupType,
        group_id: str,
        train_batches: List[str],
        config: Optional[Dict[str, Any]] = None,
    ) -> str:
        """启动训练任务"""
        if not ULTRALYTICS_AVAILABLE:
            raise RuntimeError("ultralytics 未安装，无法训练")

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
            version = "0.0.1"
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
        train_batches: List[str],
        auto_balance: bool,
    ) -> Path:
        """准备训练数据"""
        import shutil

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

        if not all_ok and not all_ng:
            raise ValueError("没有找到训练数据")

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
        if auto_balance and AUGMENTATIONS_AVAILABLE:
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
            "accuracy": float(getattr(results, "top1", 0) or 0),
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
        if task.model_id:
            model_stmt = select(ModelRecord).where(ModelRecord.id == task.model_id)
            model_result = await self.db.execute(model_stmt)
            model = model_result.scalar_one_or_none()

            if model and model.metrics:
                return json.loads(model.metrics)

        return {}

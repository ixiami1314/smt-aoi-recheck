import asyncio
import json
import uuid
import shutil
import random
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db_models import TrainingTaskNew, ImageRecordNew, Model
from app.services.version_service import VersionService
from app.services.data_service import DataService
from app.config import settings
from app.utils.logger import logger, log_training_event


# 尝试导入 ultralytics
ULTRALYTICS_AVAILABLE = True
try:
    from ultralytics import YOLO
except ImportError:
    ULTRALYTICS_AVAILABLE = False
    logger.warning("ultralytics 未安装，训练功能不可用")


def get_base_model_path(model_name: str) -> str:
    """获取基础模型路径，如不存在则下载到缓存目录

    Args:
        model_name: 模型名称，如 "yolov8n-cls"

    Returns:
        模型文件路径
    """
    if not ULTRALYTICS_AVAILABLE:
        raise RuntimeError("ultralytics 未安装")

    # 确保缓存目录存在
    settings.base_models_dir.mkdir(parents=True, exist_ok=True)

    # 检查缓存中是否已存在
    cached_path = settings.base_models_dir / f"{model_name}.pt"
    if cached_path.exists():
        logger.info(f"使用缓存的基础模型: {cached_path}")
        return str(cached_path)

    # 不存在则让 YOLO 下载，然后移动到缓存目录
    logger.info(f"下载基础模型: {model_name}")
    model = YOLO(f"{model_name}.pt")

    # YOLO 下载后会放到 ~/.config/ultralytics/ 目录
    # 我们需要将模型保存到缓存目录
    import os

    # 获取下载后的模型路径
    downloaded_path = model.ckpt_path if hasattr(model, 'ckpt_path') else f"{model_name}.pt"
    if os.path.exists(downloaded_path) and downloaded_path != str(cached_path):
        shutil.move(downloaded_path, str(cached_path))
        logger.info(f"基础模型已缓存到: {cached_path}")

    return str(cached_path)


class TrainService:
    """模型训练服务（新版）"""

    def __init__(self, db: AsyncSession):
        self.db = db
        self.version_service = VersionService(db)
        self.data_service = DataService(db)

    async def start_training(
        self,
        model_id: int,
        batch_ids: List[str],
        config: Optional[Dict[str, Any]] = None,
    ) -> str:
        """启动训练任务

        Args:
            model_id: 模型ID
            batch_ids: 训练批次ID列表
            config: 训练配置（epochs, batch_size等）

        Returns:
            task_id: 任务ID
        """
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
            # 更新状态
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
            logger.info(f"训练完成: task_id={task_id}, version={task.target_version}")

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
        """准备训练数据目录"""
        # 获取训练图片
        images = await self.data_service.get_training_images(model_id, batch_ids)

        if not images:
            raise ValueError("没有找到训练数据")

        # 创建数据集目录
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        dataset_dir = settings.data_dir / "datasets" / model_name / f"train_{timestamp}"
        train_ok_dir = dataset_dir / "train" / "OK"
        train_ng_dir = dataset_dir / "train" / "NG"
        val_ok_dir = dataset_dir / "val" / "OK"
        val_ng_dir = dataset_dir / "val" / "NG"

        for d in [train_ok_dir, train_ng_dir, val_ok_dir, val_ng_dir]:
            d.mkdir(parents=True, exist_ok=True)

        # 分类图片
        ok_images = [img for img in images if img.label == "OK"]
        ng_images = [img for img in images if img.label == "NG"]

        logger.info(f"训练数据: OK={len(ok_images)}, NG={len(ng_images)}")

        # 划分训练/验证集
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

        logger.info(f"数据集目录: {dataset_dir}")
        return dataset_dir

    async def _train_model(
        self,
        data_dir: Path,
        task_id: str,
        config: Dict[str, Any],
    ) -> tuple[Path, Dict[str, float]]:
        """执行模型训练"""
        # 获取缓存的预训练模型路径
        base_model_name = config.get("model", "yolov8n-cls")
        base_model_path = get_base_model_path(base_model_name)

        model = YOLO(base_model_path)

        # 获取模型信息用于构建版本化存储路径
        task = await self._get_task(task_id)
        model_obj = await self._get_model(task.model_id)

        # 版本化存储目录: /data/models/${model_name}/${version}/
        version_dir = settings.models_dir / model_obj.name / f"v{task.target_version}"
        version_dir.mkdir(parents=True, exist_ok=True)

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
        """获取训练状态"""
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
        """停止训练"""
        task = await self._get_task(task_id)
        if task and task.status == "running":
            task.status = "stopped"
            task.completed_at = datetime.now()
            await self.db.commit()
            log_training_event(task_id=task_id, event="训练已停止")
            return True
        return False

    async def list_tasks(
        self,
        model_id: Optional[int] = None,
        status: Optional[str] = None,
        limit: int = 50,
    ) -> List[dict]:
        """列出训练任务"""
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
                "completed_at": t.completed_at,
            }
            for t in tasks
        ]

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


# 数据增强相关
AUGMENTATION_AVAILABLE = True
try:
    import cv2
    import numpy as np

    def augment_image(src_path: str, dst_dir: Path, base_name: str, aug_id: int):
        """对图片进行数据增强"""
        img = cv2.imread(src_path)
        if img is None:
            return

        # 根据aug_id选择不同的增强方式
        if aug_id == 0:
            # 水平翻转
            aug_img = cv2.flip(img, 1)
            suffix = "flip_h"
        elif aug_id == 1:
            # 垂直翻转
            aug_img = cv2.flip(img, 0)
            suffix = "flip_v"
        elif aug_id == 2:
            # 旋转90度
            aug_img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            suffix = "rot90"
        elif aug_id == 3:
            # 旋转180度
            aug_img = cv2.rotate(img, cv2.ROTATE_180)
            suffix = "rot180"
        elif aug_id == 4:
            # 亮度调整 +20%
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.2, 0, 255).astype(np.uint8)
            aug_img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            suffix = "bright"
        elif aug_id == 5:
            # 亮度调整 -20%
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 0.8, 0, 255).astype(np.uint8)
            aug_img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            suffix = "dark"
        else:
            # 对比度增强
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            aug_img = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
            suffix = "contrast"

        # 保存增强后的图片
        ext = ".jpg"
        dst_path = dst_dir / f"{base_name}_aug_{suffix}{ext}"
        cv2.imwrite(str(dst_path), aug_img)

except ImportError:
    AUGMENTATION_AVAILABLE = False
    logger.warning("opencv/numpy 未安装，数据增强功能不可用")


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
        # 使用独立的数据库会话，避免跨线程共享 session
        from app.models.database import async_session_factory
        async with async_session_factory() as train_db:
            try:
                # 重新加载 task
                stmt = select(TrainingTaskNew).where(TrainingTaskNew.task_id == task_id)
                result = await train_db.execute(stmt)
                task = result.scalar_one_or_none()
                if not task:
                    return

                # 更新状态
                task.status = "running"
                task.started_at = datetime.now()
                await train_db.commit()

                config = json.loads(task.config)

                # 检查是否在启动前已被停止
                if task.status == "stopped":
                    logger.info(f"训练任务在启动前已被停止: {task_id}")
                    return

                # 获取模型信息
                stmt = select(Model).where(Model.id == task.model_id)
                result = await train_db.execute(stmt)
                model_obj = result.scalar_one_or_none()
                if not model_obj:
                    raise ValueError(f"模型不存在: {task.model_id}")

                # 准备数据（文件IO操作放到线程中）
                data_dir = await asyncio.to_thread(
                    self._sync_prepare_data,
                    task.model_id, json.loads(task.batch_ids), model_obj.name, train_db,
                )

                # 数据准备完成后再次检查是否已被停止
                await train_db.refresh(task)
                if task.status == "stopped":
                    logger.info(f"训练任务在数据准备后被停止: {task_id}")
                    return

                # 在线程中执行训练（避免阻塞事件循环）
                model_path, metrics = await asyncio.to_thread(
                    self._sync_train,
                    data_dir, task_id, config, model_obj.name, task.target_version,
                )

                # 标记版本完成
                version_svc = VersionService(train_db)
                await version_svc.complete_version(version_id, str(model_path), metrics)

                # 重新加载 task（可能被其他协程修改过）
                stmt = select(TrainingTaskNew).where(TrainingTaskNew.task_id == task_id)
                result = await train_db.execute(stmt)
                task = result.scalar_one_or_none()
                if task:
                    task.status = "completed"
                    task.progress = 100
                    task.completed_at = datetime.now()
                    await train_db.commit()

                log_training_event(task_id=task_id, event="训练完成", details={"version": task.target_version if task else "unknown"})
                logger.info(f"训练完成: task_id={task_id}")

                # 训练完成后自动进行特征分布分析
                try:
                    from app.services.distribution_service import DistributionService
                    dist_service = DistributionService(train_db)
                    await dist_service.analyze_distribution(version_id)
                    logger.info(f"特征分布分析完成: version_id={version_id}")
                except Exception as e:
                    logger.warning(f"特征分布分析失败（不影响训练结果）: {e}")

            except Exception as e:
                logger.error(f"训练失败: {task_id}, {str(e)}")
                try:
                    stmt = select(TrainingTaskNew).where(TrainingTaskNew.task_id == task_id)
                    result = await train_db.execute(stmt)
                    task = result.scalar_one_or_none()
                    if task:
                        task.status = "failed"
                        task.error_message = str(e)
                        task.completed_at = datetime.now()
                        await train_db.commit()

                    version_svc = VersionService(train_db)
                    await version_svc.fail_version(version_id, str(e))
                except Exception as inner_e:
                    logger.error(f"更新失败状态异常: {inner_e}")

    def _sync_prepare_data(
        self,
        model_id: int,
        batch_ids: List[str],
        model_name: str,
        db,
    ) -> Path:
        """同步准备训练数据（在线程中运行）"""
        # 使用同步方式查询图片
        import asyncio
        from app.models.db_models import ImageRecordNew

        # 直接用已有数据库会话查询（在线程中需要新的同步会话）
        # 由于我们在 to_thread 中，需要创建同步查询
        # 这里使用一个简化方案：直接查询文件系统中的图片
        images_dir = settings.data_dir / "images" / str(model_id)

        ok_files = []
        ng_files = []

        for bid in batch_ids:
            batch_dir = images_dir / bid
            if not batch_dir.exists():
                continue
            for f in batch_dir.iterdir():
                if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif"}:
                    if "_OK." in f.name:
                        ok_files.append(f)
                    elif "_NG." in f.name:
                        ng_files.append(f)
                    else:
                        ok_files.append(f)  # 默认OK

        # 如果文件系统没找到，从数据库记录中获取路径
        if not ok_files and not ng_files:
            # 用异步方式获取（在新的事件循环中）
            async def _get_images():
                from app.models.database import async_session_factory
                async with async_session_factory() as session:
                    stmt = select(ImageRecordNew).where(
                        ImageRecordNew.model_id == model_id,
                        ImageRecordNew.batch_id.in_(batch_ids),
                        ImageRecordNew.is_deleted == False,  # noqa: E712
                    )
                    result = await session.execute(stmt)
                    return list(result.scalars().all())

            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    # 如果事件循环已在运行，使用 nest_asyncio 或新线程
                    import concurrent.futures
                    with concurrent.futures.ThreadPoolExecutor() as pool:
                        db_images = pool.submit(
                            lambda: asyncio.run(_get_images())
                        ).result()
                else:
                    db_images = loop.run_until_complete(_get_images())
            except RuntimeError:
                db_images = asyncio.run(_get_images())

            for img in db_images:
                if img.label == "OK":
                    ok_files.append(Path(img.file_path))
                elif img.label == "NG":
                    ng_files.append(Path(img.file_path))

        if not ok_files and not ng_files:
            raise ValueError("没有找到训练数据")

        logger.info(f"原始数据: OK={len(ok_files)}, NG={len(ng_files)}")

        # 创建数据集目录
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        dataset_dir = settings.data_dir / "datasets" / model_name / f"train_{timestamp}"
        train_ok_dir = dataset_dir / "train" / "OK"
        train_ng_dir = dataset_dir / "train" / "NG"
        val_ok_dir = dataset_dir / "val" / "OK"
        val_ng_dir = dataset_dir / "val" / "NG"

        for d in [train_ok_dir, train_ng_dir, val_ok_dir, val_ng_dir]:
            d.mkdir(parents=True, exist_ok=True)

        # 划分训练/验证集
        random.shuffle(ok_files)
        random.shuffle(ng_files)

        val_ratio = 0.2
        val_ok_count = int(len(ok_files) * val_ratio)
        val_ng_count = max(1, int(len(ng_files) * val_ratio))

        # 复制OK图片
        for f in ok_files[:val_ok_count]:
            shutil.copy(str(f), val_ok_dir / f.name)
        for f in ok_files[val_ok_count:]:
            shutil.copy(str(f), train_ok_dir / f.name)

        # 计算需要过采样的倍数（目标：OK:NG ≈ 2:1）
        ok_train_count = len(ok_files) - val_ok_count
        ng_train_count = len(ng_files) - val_ng_count

        if ng_train_count > 0 and ok_train_count > ng_train_count:
            oversample_ratio = min(5, (ok_train_count // ng_train_count) + 1)
        else:
            oversample_ratio = 1

        logger.info(f"NG过采样倍数: {oversample_ratio}x (目标平衡OK:NG≈2:1)")

        # 复制NG验证集
        for f in ng_files[:val_ng_count]:
            shutil.copy(str(f), val_ng_dir / f.name)

        # 复制并增强NG训练集
        ng_train_files = ng_files[val_ng_count:]
        for f in ng_train_files:
            base_name = f.stem

            # 原图
            shutil.copy(str(f), train_ng_dir / f.name)

            # 数据增强
            if AUGMENTATION_AVAILABLE:
                for aug_id in range(min(oversample_ratio - 1, 7)):
                    augment_image(str(f), train_ng_dir, base_name, aug_id)

        # 统计最终数据量
        final_ok = len(ok_files) - val_ok_count
        final_ng = len(list(train_ng_dir.glob("*.jpg")))
        logger.info(f"训练集: OK={final_ok}, NG={final_ng} (平衡后比例 {final_ok/max(1,final_ng):.1f}:1)")
        logger.info(f"数据集目录: {dataset_dir}")
        return dataset_dir

    def _sync_train(
        self,
        data_dir: Path,
        task_id: str,
        config: Dict[str, Any],
        model_name: str,
        target_version: int,
    ) -> tuple:
        """同步执行模型训练（在线程中运行，不阻塞事件循环）"""
        # 获取缓存的预训练模型路径
        base_model_name = config.get("model", "yolov8n-cls")
        base_model_path = get_base_model_path(base_model_name)

        model = YOLO(base_model_path)

        # 版本化存储目录: /data/models/${model_name}/${version}/
        version_dir = settings.models_dir / model_name / f"v{target_version}"
        version_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"开始YOLO训练: task_id={task_id}, epochs={config['epochs']}, data={data_dir}, type={config.get('model_type', 'classification')}")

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

        if config.get("model_type") == "detection":
            metrics = {
                "mAP50": float(getattr(results, "box", None) and getattr(results.box, "map50", 0) or 0),
                "mAP50-95": float(getattr(results, "box", None) and getattr(results.box, "map", 0) or 0),
            }
        else:
            metrics = {"accuracy": float(getattr(results, "top1", 0) or 0)}

        logger.info(f"YOLO训练完成: task_id={task_id}, metrics={metrics}, model={model_path}")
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
        if task and task.status in ("running", "pending"):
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

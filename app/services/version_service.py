import json
from typing import Optional, List, Dict, Any
from datetime import datetime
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
        """创建新版本号（训练开始时调用）"""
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
        logger.info(f"创建新版本: model_id={model_id}, version={next_version}")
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
        version.trained_at = datetime.now()
        await self.db.commit()
        logger.info(f"版本训练完成: version_id={version_id}, file={file_path}")
        return True

    async def fail_version(self, version_id: int, error: str) -> bool:
        """标记版本训练失败"""
        version = await self.get_by_id(version_id)
        if not version:
            return False

        version.status = "failed"
        version.metrics = json.dumps({"error": error})
        await self.db.commit()
        logger.error(f"版本训练失败: version_id={version_id}, error={error}")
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
        engine_type = getattr(model, 'model_type', 'classification') or 'classification'
        model_key = f"{model.name}_v{version.version}"
        self.model_manager.load_engine(model_key, version.file_path, engine_type)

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
            model_key = f"{model.name}_v{version.version}"
            self.model_manager.unload_engine(model_key)

        version.is_loaded = 0
        await self.db.commit()
        logger.info(f"版本已卸载: {model.name}/v{version.version}" if model else "版本已卸载")
        return True

    async def activate_version(self, version_id: int) -> bool:
        """激活版本（设为推理用版本）- 原子操作"""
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
        logger.info(f"版本已删除: version_id={version_id}")
        return True

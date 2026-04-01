import json
from typing import Optional, List
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db_models import Model, ModelVersion
from app.models.schemas import ModelType


class ModelService:
    """模型管理服务"""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def create_model(
        self,
        name: str,
        model_type: str,
        model_engine_type: str = "classification",
        classes: Optional[List[str]] = None,
        description: Optional[str] = None,
    ) -> Model:
        """创建模型"""
        existing = await self.get_by_name(name)
        if existing:
            raise ValueError(f"模型名称已存在: {name}")

        model = Model(
            name=name,
            type=model_type,
            model_type=model_engine_type,
            classes=json.dumps(classes or ["OK", "NG"]),
            description=description,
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

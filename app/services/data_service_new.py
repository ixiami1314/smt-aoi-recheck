from pathlib import Path
from typing import Optional, List
from datetime import datetime

from sqlalchemy import select, func, delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db_models import ImageRecordNew, Model
from app.models.schemas import LabelTypeNew
from app.utils.logger import logger


class DataServiceNew:
    """数据管理服务（新版）"""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def import_images(
        self,
        model_id: int,
        batch_id: str,
        images: List[dict],
    ) -> dict:
        """批量导入图片

        Args:
            model_id: 模型ID
            batch_id: 批次ID
            images: 图片列表 [{"path": "...", "label": "OK"}, ...]

        Returns:
            {"imported": n, "skipped": m, "errors": [...]}
        """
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

                # 标签值转换
                label_value = label.value if hasattr(label, 'value') else label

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
                    label=label_value,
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

    async def get_image_by_id(self, image_id: int) -> Optional[ImageRecordNew]:
        """根据ID获取图片"""
        stmt = select(ImageRecordNew).where(ImageRecordNew.id == image_id)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def get_images(
        self,
        model_id: Optional[int] = None,
        label: Optional[LabelTypeNew] = None,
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
            .order_by(ImageRecordNew.batch_id)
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

    async def update_image_label(self, image_id: int, label: str) -> bool:
        """更新图片标签"""
        record = await self.get_image_by_id(image_id)
        if not record:
            return False

        record.label = label
        await self.db.commit()
        return True

    async def get_training_images(
        self,
        model_id: int,
        batch_ids: List[str],
    ) -> List[ImageRecordNew]:
        """获取训练用图片（仅 OK/NG 标签）"""
        stmt = select(ImageRecordNew).where(
            ImageRecordNew.model_id == model_id,
            ImageRecordNew.batch_id.in_(batch_ids),
            ImageRecordNew.label.in_(["OK", "NG"]),
        )
        result = await self.db.execute(stmt)
        return list(result.scalars().all())

import json
from pathlib import Path
from typing import Optional
from datetime import datetime

from sqlalchemy import select, func, delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db_models import ImageRecord
from app.models.schemas import (
    GroupType, DefectType, LabelType,
    ImageMetaResponse, ImageListResponse,
    ScanResponse, StatsResponse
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
        base_stmt = select(ImageRecord).where(
            ImageRecord.group_type == group_type.value,
            ImageRecord.group_id == group_id
        )

        # 总数
        total = await self.db.scalar(
            select(func.count()).select_from(base_stmt.subquery())
        ) or 0

        # OK数量
        ok_count = await self.db.scalar(
            select(func.count()).select_from(
                base_stmt.where(ImageRecord.label == "OK").subquery()
            )
        ) or 0

        # NG数量
        ng_count = await self.db.scalar(
            select(func.count()).select_from(
                base_stmt.where(ImageRecord.label == "NG").subquery()
            )
        ) or 0

        # 缺陷类型分布
        defect_stmt = (
            select(ImageRecord.defect_type, func.count())
            .where(
                ImageRecord.group_type == group_type.value,
                ImageRecord.group_id == group_id
            )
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

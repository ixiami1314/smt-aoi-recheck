"""
文件名解析器（旧版）

DEPRECATED: 此模块已废弃，仅被旧版 API (/api/xxx) 使用。
新版 API (/api/v2/xxx) 不再依赖文件名解析，改用客户端直接传递元数据。
待旧版 API 完全下线后可删除此文件。
"""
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

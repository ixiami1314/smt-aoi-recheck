import pytest
from app.utils.parser import FileNameParser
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


def test_parse_unknown_defect():
    """测试未知缺陷类型"""
    result = FileNameParser.parse("S00051_P080_XX_OK_L87_051-005458-00-TOP-V01.jpg")

    assert result is not None
    assert result.defect_type == DefectType.UNKNOWN


def test_parse_various_defect_types():
    """测试各种缺陷类型"""
    defect_codes = ["XH", "QS", "LT", "QJ", "PY"]

    for code in defect_codes:
        result = FileNameParser.parse(
            f"S00051_P080_{code}_OK_L87_051-005458-00-TOP-V01.jpg"
        )
        assert result is not None
        assert result.defect_type == DefectType(code)

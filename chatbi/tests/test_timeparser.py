"""确定性时间解析器测试（第二轮 #4）。"""
from datetime import date

import pytest

from chatbi.metamodel import Defaults
from chatbi.timeparser import TimeParseError, parse_time_expr

TODAY = date(2026, 8, 25)
DEFAULTS = Defaults()


@pytest.mark.parametrize("expr,start,end,grain", [
    ("上个月", "2026-07-01", "2026-07-31", "month"),
    ("上上个月", "2026-06-01", "2026-06-30", "month"),
    ("本月", "2026-08-01", "2026-08-25", "day"),
    ("近3个月", "2026-06-01", "2026-08-25", "month"),
    ("近7天", "2026-08-19", "2026-08-25", "day"),
    ("上季度", "2026-04-01", "2026-06-30", "month"),
    ("本季度", "2026-07-01", "2026-08-25", "month"),
    ("去年", "2025-01-01", "2025-12-31", "month"),
    ("2026-07", "2026-07-01", "2026-07-31", "month"),
    ("2026-07-01~2026-07-31", "2026-07-01", "2026-07-31", "month"),
    ("上半年", "2026-01-01", "2026-06-30", "month"),
    ("下半年", "2026-07-01", "2026-12-31", "month"),
])
def test_parse(expr, start, end, grain):
    r = parse_time_expr(expr, today=TODAY, defaults=DEFAULTS)
    assert (r.start_iso, r.end_iso, r.grain) == (start, end, grain)


def test_glossary_term():
    from chatbi.metamodel import GlossaryTerm
    glossary = {"双十一": GlossaryTerm(term="双十一", resolve_type="time_range",
                                       value=("{year}-11-01", "{year}-11-11"))}
    r = parse_time_expr("双十一", today=TODAY, defaults=DEFAULTS, glossary=glossary)
    assert (r.start_iso, r.end_iso) == ("2026-11-01", "2026-11-11")


def test_deterministic():
    a = parse_time_expr("上个月", today=TODAY, defaults=DEFAULTS)
    b = parse_time_expr("上个月", today=TODAY, defaults=DEFAULTS)
    assert a == b
    assert "确定性时间解析器生成" in a.assumption


def test_rejects_unknown():
    with pytest.raises(TimeParseError):
        parse_time_expr("前段时间", today=TODAY, defaults=DEFAULTS)


def test_fiscal_not_silent():
    with pytest.raises(TimeParseError):
        parse_time_expr("上个月", today=TODAY, defaults=Defaults(calendar="fiscal"))

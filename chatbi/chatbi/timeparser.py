"""确定性时间解析器（第二轮 #4）。

原则：LLM 只抽取相对表达式，本模块负责解析为绝对区间并生成 assumption。
同一输入必得同一输出（解析器自身持有 today 注入，测试可固定）。
财务历（fiscal）在 P1 实现，当前显式抛错而非静默按自然历处理。
"""
from __future__ import annotations

import calendar as _cal
import re
from dataclasses import dataclass
from datetime import date, timedelta

from .metamodel import Defaults, GlossaryTerm


class TimeParseError(Exception):
    pass


@dataclass(frozen=True)
class TimeRange:
    start: date
    end: date
    grain: str  # day / month
    source_expr: str
    assumption: str

    @property
    def start_iso(self) -> str:
        return self.start.isoformat()

    @property
    def end_iso(self) -> str:
        return self.end.isoformat()


_REL_PATTERNS = [
    (re.compile(r"^本月$"), "this_month"),
    (re.compile(r"^上个月$"), "last_month"),
    (re.compile(r"^上上个月$"), "month_before_last"),
    (re.compile(r"^本季度$"), "this_quarter"),
    (re.compile(r"^上季度$"), "last_quarter"),
    (re.compile(r"^上半年$"), "first_half"),
    (re.compile(r"^下半年$"), "second_half"),
    (re.compile(r"^今年$"), "this_year"),
    (re.compile(r"^去年$"), "last_year"),
    (re.compile(r"^近半年$"), "last_6_months"),
    (re.compile(r"^近(\d+)个月$"), "last_n_months"),
    (re.compile(r"^近(\d+)天$"), "last_n_days"),
    (re.compile(r"^近(\d+)周$"), "last_n_weeks"),
    (re.compile(r"^(\d{4})-(\d{2})$"), "explicit_month"),
    (re.compile(r"^(\d{4})-(\d{2})-(\d{2})$"), "explicit_day"),
    (re.compile(r"^(\d{4}-\d{2}-\d{2})[~～.]{1,2}(\d{4}-\d{2}-\d{2})$"), "explicit_range"),
    (re.compile(r"^(\d{4})年(\d{1,2})月$"), "abs_year_month"),
    (re.compile(r"^(\d{1,2})月$"), "bare_month"),
]


def _month_start(d: date) -> date:
    return d.replace(day=1)


def _month_end(d: date) -> date:
    return d.replace(day=_cal.monthrange(d.year, d.month)[1])


def _add_months(d: date, n: int) -> date:
    y, m = d.year, d.month + n
    while m < 1:
        m += 12
        y -= 1
    while m > 12:
        m -= 12
        y += 1
    return d.replace(year=y, month=m)


def _quarter(d: date) -> tuple[int, int]:
    q = (d.month - 1) // 3
    return d.year, q


def _quarter_range(year: int, q: int) -> tuple[date, date]:
    start_month = q * 3 + 1
    start = date(year, start_month, 1)
    end = _month_end(date(year, start_month + 2, 1))
    return start, end


def parse_time_expr(expr: str, *, today: date, defaults: Defaults,
                    glossary: dict[str, GlossaryTerm] | None = None) -> TimeRange:
    """将相对/绝对时间表达式解析为绝对区间。确定性：同输入同输出。"""
    if defaults.calendar != "natural":
        raise TimeParseError(f"历法 {defaults.calendar} 尚未实现（P1），拒绝静默按自然历解析")

    expr = expr.strip()
    glossary = glossary or {}
    if expr in glossary:
        term = glossary[expr]
        if term.resolve_type != "time_range":
            raise TimeParseError(f"术语 {expr} 不是时间范围类型")
        year = today.year
        start_s, end_s = (v.format(year=year) for v in term.value)
        start, end = date.fromisoformat(start_s), date.fromisoformat(end_s)
        if end < today:
            year = today.year  # 当年未过则用当年；已过则仍用当年（回看）
        return _mk(expr, start, end)

    for pattern, kind in _REL_PATTERNS:
        m = pattern.match(expr)
        if not m:
            continue
        if kind == "this_month":
            return _mk(expr, _month_start(today), today)
        if kind == "last_month":
            lm = _add_months(today, -1)
            return _mk(expr, _month_start(lm), _month_end(lm))
        if kind == "month_before_last":
            mbl = _add_months(today, -2)
            return _mk(expr, _month_start(mbl), _month_end(mbl))
        if kind == "this_quarter":
            y, q = _quarter(today)
            start, _ = _quarter_range(y, q)
            return _mk(expr, start, today)
        if kind == "last_quarter":
            y, q = _quarter(today)
            y, q = (y - 1, 3) if q == 0 else (y, q - 1)
            start, end = _quarter_range(y, q)
            return _mk(expr, start, end)
        if kind == "first_half":
            return _mk(expr, date(today.year, 1, 1), date(today.year, 6, 30))
        if kind == "second_half":
            return _mk(expr, date(today.year, 7, 1), date(today.year, 12, 31))
        if kind == "this_year":
            return _mk(expr, date(today.year, 1, 1), today)
        if kind == "last_year":
            return _mk(expr, date(today.year - 1, 1, 1), date(today.year - 1, 12, 31))
        if kind == "last_6_months":
            start = _month_start(_add_months(today, -5))
            return _mk(expr, start, today)
        if kind == "last_n_months":
            n = int(m.group(1))
            if not 1 <= n <= 36:
                raise TimeParseError(f"近N个月超出支持范围: {n}")
            start = _month_start(_add_months(today, -(n - 1)))
            return _mk(expr, start, today)
        if kind == "last_n_days":
            n = int(m.group(1))
            if not 1 <= n <= 400:
                raise TimeParseError(f"近N天超出支持范围: {n}")
            return _mk(expr, today - timedelta(days=n - 1), today)
        if kind == "last_n_weeks":
            n = int(m.group(1))
            if not 1 <= n <= 60:
                raise TimeParseError(f"近N周超出支持范围: {n}")
            return _mk(expr, today - timedelta(weeks=n) + timedelta(days=1), today)
        if kind == "explicit_month":
            y, mo = int(m.group(1)), int(m.group(2))
            d = date(y, mo, 1)
            return _mk(expr, _month_start(d), _month_end(d))
        if kind == "explicit_day":
            d = date.fromisoformat(expr)
            return _mk(expr, d, d)
        if kind == "explicit_range":
            start, end = date.fromisoformat(m.group(1)), date.fromisoformat(m.group(2))
            if end < start:
                raise TimeParseError(f"时间范围起止倒置: {expr}")
            return _mk(expr, start, end)
        if kind == "abs_year_month":
            y, mo = int(m.group(1)), int(m.group(2))
            if not 1 <= mo <= 12:
                raise TimeParseError(f"月份不合法: {expr}")
            d = date(y, mo, 1)
            return _mk(expr, _month_start(d), _month_end(d))
        if kind == "bare_month":
            mo = int(m.group(1))
            if not 1 <= mo <= 12:
                raise TimeParseError(f"月份不合法: {expr}")
            y = today.year if mo <= today.month else today.year - 1
            d = date(y, mo, 1)
            return _mk(expr, _month_start(d), _month_end(d))

    raise TimeParseError(f"无法解析时间表达式: {expr!r}（LLM 应只抽取受支持的相对表达式）")


def _mk(expr: str, start: date, end: date) -> TimeRange:
    days = (end - start).days + 1
    months_covered = (end.year - start.year) * 12 + (end.month - start.month) + 1
    if start.day == 1 and (end == _month_end(end) or months_covered >= 2):
        grain = "month"
    elif days <= 92:
        grain = "day"
    else:
        grain = "month"
    assumption = f"'{expr}'解析为 {start.isoformat()} ~ {end.isoformat()}（确定性时间解析器生成）"
    return TimeRange(start=start, end=end, grain=grain, source_expr=expr, assumption=assumption)

"""DuckDB 执行引擎：与 SQLite 引擎同接口（run/scalar），用于多引擎差分（T1.5）。

类型映射保持与 SQLite 语义一致：声明 REAL→DOUBLE、INT→BIGINT、其余 VARCHAR，
ISO 日期字符串按字典序比较，与 SQLite 行为相同。
"""
from __future__ import annotations

from pathlib import Path

import duckdb

from .engine import ReadOnlyEngine

_TYPE_MAP = (("REAL", "DOUBLE"), ("FLOAT", "DOUBLE"), ("DOUBLE", "DOUBLE"),
             ("INT", "BIGINT"), ("BIGINT", "BIGINT"))


def _map_type(declared: str, col_name: str = "") -> str:
    up = declared.upper()
    if "DATE" in up or col_name.endswith("_date"):
        return "DATE"   # ISO 串按 DATE 装载，strftime 等方言函数才可用
    for key, target in _TYPE_MAP:
        if key in up:
            return target
    return "VARCHAR"


class DuckDBEngine:
    def __init__(self) -> None:
        self.conn = duckdb.connect(":memory:")

    @classmethod
    def from_sqlite(cls, sqlite_path: str | Path, tables: list[str]) -> "DuckDBEngine":
        eng = cls()
        src = ReadOnlyEngine(sqlite_path)
        for table in tables:
            info = src.run(f"PRAGMA table_info({table})")
            cols = [(row[1], _map_type(row[2], row[1])) for row in info]
            coldefs = ", ".join(f'"{name}" {ctype}' for name, ctype in cols)
            eng.conn.execute(f'CREATE TABLE "{table}" ({coldefs})')
            rows = src.run(f"SELECT * FROM {table}")
            placeholders = ", ".join("?" for _ in cols)
            eng.conn.executemany(f'INSERT INTO "{table}" VALUES ({placeholders})', rows)
        return eng

    def run(self, sql: str, params: tuple = ()) -> list[tuple]:
        return self.conn.execute(sql, params).fetchall()

    def scalar(self, sql: str, params: tuple = ()) -> object:
        rows = self.run(sql, params)
        return rows[0][0] if rows else None

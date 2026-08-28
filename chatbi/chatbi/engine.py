"""只读查询执行（方案 §4.3：只读专用账号，数据库层面兜底）。"""
from __future__ import annotations

import sqlite3
from pathlib import Path


class ReadOnlyEngine:
    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)

    def run(self, sql: str, params: tuple = ()) -> list[tuple]:
        conn = self._connect()
        try:
            return conn.execute(sql, params).fetchall()
        finally:
            conn.close()

    def scalar(self, sql: str, params: tuple = ()) -> object:
        rows = self.run(sql, params)
        return rows[0][0] if rows else None

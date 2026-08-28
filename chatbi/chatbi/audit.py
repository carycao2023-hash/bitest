"""审计日志（§9/安全）：结构化记录每轮问答与权限决策链路，只追加 JSONL。

生产化待办：落盘改为不可篡改存储（WORM/签名链）、接入 SIEM。
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class AuditRecord:
    ts: float
    trace_id: str
    principal: str
    roles: list = field(default_factory=list)
    clearance: str = ""
    text: str = ""
    intent: str = ""
    gate: str = ""
    ok: bool = False
    metrics: list = field(default_factory=list)
    rls_fingerprint: str = ""
    note: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


class AuditLog:
    def __init__(self, sink: Path | str):
        self.sink = Path(sink)
        self._lock = threading.Lock()

    def record(self, rec: AuditRecord) -> None:
        with self._lock:
            with self.sink.open("a", encoding="utf-8") as f:
                f.write(rec.to_json() + "\n")

    def read_all(self) -> list[dict]:
        if not self.sink.exists():
            return []
        return [json.loads(line) for line in
                self.sink.read_text(encoding="utf-8").splitlines() if line.strip()]

"""反馈闭环（校准的数据基础，第二轮 #5 闭环）：👍/👎 作为正确性标签。

标签 + 对应轮次的原始置信度 = 校准拟合样本（run_eval 的线上版）。
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

VALID_VERDICTS = ("up", "down")


@dataclass
class FeedbackRecord:
    ts: float
    trace_id: str
    session_id: str
    principal: str
    text: str
    verdict: str               # up=正确 / down=错误
    raw_confidence: float = 0.0
    calibrated: float = 0.0

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


class FeedbackStore:
    def __init__(self, sink: Path | str):
        self.sink = Path(sink)
        self._lock = threading.Lock()

    def record(self, rec: FeedbackRecord) -> None:
        with self._lock:
            with self.sink.open("a", encoding="utf-8") as f:
                f.write(rec.to_json() + "\n")

    def read_all(self) -> list[dict]:
        if not self.sink.exists():
            return []
        return [json.loads(line) for line in
                self.sink.read_text(encoding="utf-8").splitlines() if line.strip()]

    def summarize(self) -> dict:
        rows = self.read_all()
        up = sum(1 for r in rows if r["verdict"] == "up")
        down = len(rows) - up
        return {"total": len(rows), "up": up, "down": down,
                "up_rate": round(up / len(rows), 4) if rows else None}

    def pairs_for_calibration(self) -> list[tuple[float, bool]]:
        """(原始置信度, 是否正确) → 供 CalibrationService.fit 线上重标定。"""
        return [(r["raw_confidence"], r["verdict"] == "up") for r in self.read_all()]

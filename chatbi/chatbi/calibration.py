"""置信度校准：可靠性图 + PAV 单调化（第二轮 #5）。

原则：门控不使用自报原始分。用评测集拟合"原始分→实测正确率"映射，
门控消费校准后分数；模型/规则升级后必须重新标定（run_eval.py 触发）。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


def _pav(values: list[float], weights: list[int]) -> list[float]:
    """Pool Adjacent Violators：把分桶正确率单调化（每桶一个输出值，按样本数加权）。"""
    blocks: list[list[float]] = [[v, w, 1] for v, w in zip(values, weights)]  # [值, 权重, 覆盖桶数]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            v1, w1, s1 = blocks[i]
            v2, w2, s2 = blocks[i + 1]
            blocks[i] = [(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, s1 + s2]
            del blocks[i + 1]
            if i > 0:
                i -= 1
        else:
            i += 1
    out: list[float] = []
    for v, _, span in blocks:
        out.extend([v] * span)
    return out


@dataclass
class CalibrationService:
    n_bins: int = 10
    bin_correct: list[float] = field(default_factory=list)  # 每桶校准后正确率
    n_samples: int = 0

    def fit(self, pairs: list[tuple[float, bool]]) -> None:
        """pairs: (原始分, 是否实际正确)。输出恰好 n_bins 个校准值。"""
        bins: list[list[float]] = [[] for _ in range(self.n_bins)]
        for raw, correct in pairs:
            idx = min(int(raw * self.n_bins), self.n_bins - 1)
            bins[idx].append(1.0 if correct else 0.0)
        values, weights = [], []
        for b in bins:
            if b:
                values.append(sum(b) / len(b))
                weights.append(len(b))
            else:
                values.append(0.5)   # 空桶先验 0.5
                weights.append(1)
        self.bin_correct = _pav(values, weights)
        self.n_samples = len(pairs)

    def calibrate(self, raw: float) -> float:
        if not self.bin_correct:
            return round(raw, 3)  # 未拟合时恒等映射（上线前必须拟合，见 run_eval）
        idx = min(int(raw * self.n_bins), self.n_bins - 1)
        return round(self.bin_correct[idx], 3)

    @classmethod
    def from_json_file(cls, path: str | Path) -> "CalibrationService":
        """加载 run_eval.py 拟合产物；文件不存在则返回未拟合实例（恒等映射）。"""
        p = Path(path)
        cal = cls()
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            cal.n_bins = data.get("n_bins", cls.n_bins)
            cal.bin_correct = data.get("bin_correct", [])
            cal.n_samples = data.get("n_samples", 0)
        return cal

    def drift(self, recent_pairs: list[tuple[float, bool]]) -> float:
        """校准漂移监控：|平均校准分 − 实测正确率|，纳入运营看板（§9）。"""
        if not recent_pairs:
            return 0.0
        pred = sum(self.calibrate(raw) for raw, _ in recent_pairs) / len(recent_pairs)
        actual = sum(1.0 if c else 0.0 for _, c in recent_pairs) / len(recent_pairs)
        return round(abs(pred - actual), 4)

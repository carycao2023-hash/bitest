"""端到端自然语言对话演示（第二阶段）：
编排层 = NLU → 校准 → 三段门控 → Skill → 四闸门 → 执行 → 解读 → 溯源。
运行：python demo2.py
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chatbi.calibration import CalibrationService
from chatbi.dialogue import DialogueState
from chatbi.metamodel import load_domain
from chatbi.orchestrator import Orchestrator
from chatbi.permissions import Principal

ROOT = Path(__file__).resolve().parent
TODAY = date(2026, 8, 25)


def main() -> None:
    domain = load_domain(ROOT / "semantic" / "sales_domain.yaml")
    cal_path = ROOT / "eval" / "calibration.json"
    cal = CalibrationService()
    if cal_path.exists():
        import json
        data = json.loads(cal_path.read_text(encoding="utf-8"))
        cal.bin_correct = data["bin_correct"]
        cal.n_samples = data["n_samples"]
        print(f"[i] 已加载校准参数（{cal.n_samples} 样本拟合）\n")
    orch = Orchestrator(domain, ROOT / "data" / "sales.db", calibration=cal)

    hq = Principal("u_hq", roles=("hq_analyst",), clearance="internal")
    east = Principal("u_east", roles=("regional_manager",),
                     attributes={"regions": ("华东",)}, clearance="internal")
    state = DialogueState()

    turns = [
        (hq,    "7月销售额按区域拆一下"),
        (hq,    "再往下看"),
        (hq,    "销售额近3个月走势"),
        (hq,    "那华南呢？"),
        (hq,    "7月销售额同比怎么样"),
        (hq,    "为什么销售额跌了"),
        (hq,    "帮我写个周报"),
        (east,  "7月华北销售额"),
        (east,  "7月毛利率"),
        (hq,    "那个啥数据给我看看"),
    ]
    for i, (principal, text) in enumerate(turns, 1):
        ans = orch.ask(text, principal, state, today=TODAY)
        print(f"Q{i} [{principal.user_id}] {text}")
        print(f"   门控={ans.gate} 意图={ans.intent or '-'} "
              f"原始分={ans.raw_confidence:.2f} 校准分={ans.calibrated:.2f}")
        print(f"   答：{ans.reply}")
        if ans.ok and ans.table:
            print(f"   表：{ans.columns} 共 {len(ans.table)} 行，首行 {ans.table[0]}")
        if ans.lineage:
            print(f"   溯源：语义层={ans.lineage.get('semantic_version')} "
                  f"指纹={str(ans.lineage.get('rls_fingerprint'))[:12]} "
                  f"模型={ans.lineage.get('model')}")
        print()


if __name__ == "__main__":
    main()

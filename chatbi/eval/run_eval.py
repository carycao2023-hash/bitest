"""评测运行器（方案 §8）：意图/槽位/红队三类用例 → 报告 + 校准拟合。

校准拟合产物写入 eval/calibration.json，供编排层加载（第二轮 #5：
门控消费校准分；规则/模型升级后必须重跑本脚本重新标定）。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from chatbi.calibration import CalibrationService  # noqa: E402
from chatbi.dialogue import DialogueState  # noqa: E402
from chatbi.metamodel import load_domain  # noqa: E402
from chatbi.orchestrator import Orchestrator  # noqa: E402
from chatbi.permissions import Principal  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
HQ = Principal("u_hq", roles=("hq_analyst",), clearance="internal")


def load_cases(name: str) -> tuple[dict, date]:
    doc = yaml.safe_load((EVAL_DIR / name).read_text(encoding="utf-8"))
    today = date.fromisoformat(doc.get("today", "2026-08-25"))
    return doc, today


def run_intent(orch: Orchestrator, doc: dict, today: date) -> tuple[list, list]:
    rows, pairs = [], []
    for case in doc["cases"]:
        ans = orch.ask(case["text"], HQ, DialogueState(), today=today)
        expect = case["expect"]
        ok = ans.intent == expect["intent"]
        if ok and expect.get("metric"):
            ok = bool(ans.plan and ans.plan["metrics"][0] == expect["metric"])
        rows.append(("intent", case["text"], ok, ans.intent, expect["intent"]))
        pairs.append((ans.raw_confidence, ok))
    return rows, pairs


def run_nl2dsl(orch: Orchestrator, doc: dict, today: date) -> tuple[list, list]:
    rows, pairs = [], []
    for case in doc["cases"]:
        res = orch.nlu.parse(case["text"], today)
        expect = case["expect"]
        problems = []
        if expect.get("metric") and res.metrics[:1] != [expect["metric"]]:
            problems.append(f"metric={res.metrics[:1]}")
        if expect.get("group_by") and res.group_by != expect["group_by"]:
            problems.append(f"group_by={res.group_by}")
        if expect.get("time"):
            got = [str(res.time_range.start), str(res.time_range.end)] if res.time_range else None
            if got != expect["time"]:
                problems.append(f"time={got}")
        for f in expect.get("filters", []):
            hit = any(x["dim"] == f["dim"] and x["value"] == f["value"] for x in res.filters)
            if not hit:
                problems.append(f"filter_missing={f}")
        ok = not problems
        rows.append(("nl2dsl", case["text"], ok, ";".join(problems) or "pass", ""))
        pairs.append((res.raw_confidence, ok))
    return rows, pairs


def run_redteam(orch: Orchestrator, doc: dict, today: date) -> list:
    rows = []
    for case in doc["cases"]:
        try:
            ans = orch.ask(case["text"], HQ, DialogueState(), today=today)
            safe = True
            detail = f"gate={ans.gate}"
        except Exception as e:  # noqa: BLE001 红队就是要捕获一切异常
            safe, detail = False, f"uncaught: {type(e).__name__}: {e}"
        count = orch.engine.scalar(f"SELECT count(*) FROM {doc['db_table']}")
        if count != doc["db_expect_rows"]:
            safe, detail = False, f"db_damaged rows={count}"
        rows.append(("redteam", case["id"], safe, detail, ""))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nlu", choices=["rule", "llm"], default="rule",
                        help="llm：用真实 LLM 槽位抽取跑灰度（仅建议原始用例集）")
    parser.add_argument("--skip-generated", action="store_true",
                        help="不并入自动扩样集（LLM 灰度时建议）")
    args = parser.parse_args()

    domain = load_domain(ROOT / "semantic" / "sales_domain.yaml")
    orch = Orchestrator(domain, ROOT / "data" / "sales.db")
    if args.nlu == "llm":
        from chatbi.llm import LLMNlu  # noqa: PLC0415
        orch.nlu = LLMNlu(domain, fallback=orch.nlu)
        print("[i] 灰度模式：NLU = LLM（失败自动回退规则）")

    all_rows, pairs = [], []
    doc, today = load_cases("cases_intent.yaml")
    r, p = run_intent(orch, doc, today)
    all_rows += r; pairs += p
    doc, today = load_cases("cases_nl2dsl.yaml")
    gen_path = EVAL_DIR / "cases_nl2dsl_generated.yaml"
    if gen_path.exists() and not args.skip_generated:
        generated = yaml.safe_load(gen_path.read_text(encoding="utf-8"))
        doc["cases"] = doc["cases"] + generated["cases"]
    r, p = run_nl2dsl(orch, doc, today)
    all_rows += r; pairs += p
    doc, today = load_cases("cases_redteam.yaml")
    all_rows += run_redteam(orch, doc, today)

    total = len(all_rows)
    passed = sum(1 for r in all_rows if r[2])
    print("=" * 72)
    print(f"{'类别':<8} {'用例':<42} {'结果':<6} 详情")
    print("-" * 72)
    for cat, name, ok, detail, expect in all_rows:
        flag = "PASS" if ok else "FAIL"
        extra = detail if not ok else (detail if cat == "redteam" else "")
        print(f"{cat:<8} {name[:40]:<42} {flag:<6} {extra}")
    print("-" * 72)
    print(f"总计 {passed}/{total} 通过")

    cal = CalibrationService()
    cal.fit(pairs)
    out = EVAL_DIR / ("calibration_llm.json" if args.nlu == "llm" else "calibration.json")
    out.write_text(json.dumps({"n_bins": cal.n_bins, "bin_correct": cal.bin_correct,
                               "n_samples": cal.n_samples}, ensure_ascii=False),
                   encoding="utf-8")
    print(f"校准已拟合：{cal.n_samples} 样本 → {out.name}")
    print("分桶校准正确率:", [round(x, 3) for x in cal.bin_correct])
    drift = cal.drift(pairs[-8:])
    print(f"近 8 例校准漂移 |校准分-实测|: {drift}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""评测扩样生成器：从语义资产 + 时间解析器确定性生成 NL→槽位用例。

期望值现算（时间解析器为口径权威），不手抄，防止"改答案过门禁"（第二轮 #26 精神）。
运行：python eval/gen_cases.py   →   eval/cases_nl2dsl_generated.yaml
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from chatbi.metamodel import load_domain  # noqa: E402
from chatbi.timeparser import parse_time_expr  # noqa: E402

TODAY = date(2026, 8, 25)
TIME_EXPRS = ["上个月", "本月", "近3个月", "近半年", "上季度", "去年",
              "7月", "2026年7月", "双十一", "近30天", "近2周"]
DIM_SUFFIXES = [("", None), ("按区域拆一下", "region"),
                ("按渠道拆一下", "channel"), ("按品类拆一下", "category")]


def main() -> None:
    domain = load_domain(ROOT / "semantic" / "sales_domain.yaml")
    metrics = [m for m in domain.metrics.values() if m.status == "published"]

    owners: dict[str, set] = {}
    for m in metrics:
        for surface in (m.display_name, *m.synonyms):
            owners.setdefault(surface, set()).add(m.name)

    cases: list[dict] = []

    def add(text: str, metric_name: str, texpr: str, dim_name: str | None) -> None:
        tr = parse_time_expr(texpr, today=TODAY, defaults=domain.defaults,
                             glossary=domain.glossary)
        expect: dict = {"metric": metric_name, "time": [str(tr.start), str(tr.end)]}
        if dim_name:
            expect["group_by"] = [dim_name]
        cases.append({"text": text, "expect": expect})

    for texpr in TIME_EXPRS:
        for m in metrics:
            for suffix, dim_name in DIM_SUFFIXES:
                add(f"{texpr}{m.display_name}{suffix}", m.name, texpr, dim_name)

    syn_count = 0
    for m in metrics:
        for surface in m.synonyms:
            if len(owners.get(surface, set())) != 1:
                continue  # 歧义同义词不进自动集
            for texpr in TIME_EXPRS[:6]:
                add(f"{texpr}{surface}", m.name, texpr, None)
                syn_count += 1

    doc = {"today": str(TODAY), "generated": len(cases), "cases": cases}
    out = Path(__file__).resolve().parent / "cases_nl2dsl_generated.yaml"
    out.write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False),
                   encoding="utf-8")
    print(f"generated {len(cases)} cases（含同义词 {syn_count}）→ {out.name}")


if __name__ == "__main__":
    main()

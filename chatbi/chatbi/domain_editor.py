"""语义层编辑台核心（T0.7）：YAML 读写 + 校验 + 版本升级 + 备份。

流程：读原始 YAML → 修改指标条目 → 写临时文件走完整 load_domain 校验
（与生产加载同一条闸门路径）→ 通过后先备份原文件再落盘。
注意：保存会丢失 YAML 注释（每次保存前自动留时间戳备份）；
RLS/ACL 不开放界面编辑（直接改 YAML，避免权限配置被误操作）。
"""
from __future__ import annotations

import copy
import datetime as dt
import os
import re
import shutil
import tempfile
from pathlib import Path

import yaml

from .compiler import _AGG_RE
from .metamodel import SemanticError, load_domain

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
VALID_STATUS = ("published", "deprecated")
VALID_SENSITIVITY = ("internal", "confidential")


class EditorError(Exception):
    """编辑校验失败（消息可直接展示给指标 owner）。"""


def load_raw(path: Path | str) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def next_version_tag() -> str:
    return f"sl-{dt.datetime.now():%Y%m%d-%H%M}"


def _find_metric(raw: dict, name: str) -> dict | None:
    return next((m for m in raw.get("metrics", []) if m.get("name") == name), None)


def upsert_metric(path: Path | str, metric: dict, probe_fn=None) -> dict:
    """校验并生成新的 YAML 字典（不落盘）；校验失败抛 EditorError。"""
    name = str(metric.get("name", "")).strip()
    if not _NAME_RE.match(name):
        raise EditorError(f"指标名须为小写字母开头的蛇形命名: {name!r}")
    display_name = str(metric.get("display_name", "")).strip()
    if not display_name:
        raise EditorError("display_name 不能为空")
    expr = str(metric.get("expr", "")).strip()
    if not _AGG_RE.match(expr):
        raise EditorError("expr 须为单一聚合表达式，如 SUM(col) / COUNT(DISTINCT col)")
    model_name = str(metric.get("model", "")).strip()
    sensitivity = str(metric.get("sensitivity", "internal"))
    status = str(metric.get("status", "published"))
    if sensitivity not in VALID_SENSITIVITY:
        raise EditorError(f"敏感度不合法: {sensitivity!r}")
    if status not in VALID_STATUS:
        raise EditorError(f"状态不合法: {status!r}")

    raw = load_raw(path)
    models = {m["name"]: m for m in raw.get("models", [])}
    if model_name not in models:
        raise EditorError(f"模型不存在: {model_name!r}")

    synonyms = metric.get("synonyms", [])
    if isinstance(synonyms, str):
        synonyms = [x.strip() for x in synonyms.split(",") if x.strip()]

    existing = _find_metric(raw, name)
    entry = {
        "name": name,
        "display_name": display_name,
        "type": "atomic",
        "model": model_name,
        "expr": expr,
        "filters": list(metric.get("filters", []) or []),
        "synonyms": list(synonyms),
        "description": str(metric.get("description", "")),
        "llm_hint": str(metric.get("llm_hint", "")),
        "unit": str(metric.get("unit", "")),
        "default_time_dim": models[model_name].get("time_column", "pay_date"),
        "owner": str(metric.get("owner", "")),
        "sensitivity": sensitivity,
        "status": status,
        "version": int(existing.get("version", 0)) + 1 if existing else 1,
    }

    # 列存在性探测（可选）：坏列名在保存前就报错
    if probe_fn is not None:
        table = models[model_name].get("table", model_name)
        try:
            probe_fn(f"SELECT {expr} AS v FROM {table} WHERE 1=0", ())
        except Exception as e:  # noqa: BLE001 引擎错误统一转编辑错误
            raise EditorError(f"表达式探测失败（列不存在或语法错误）: {e}") from e

    raw2 = copy.deepcopy(raw)
    if existing is not None:
        raw2["metrics"] = [entry if m.get("name") == name else m
                           for m in raw2["metrics"]]
    else:
        raw2["metrics"] = raw2["metrics"] + [entry]
    raw2["version_tag"] = next_version_tag()

    # 完整元模型校验：与生产加载同一条路径
    fd, tmp = tempfile.mkstemp(suffix=".yaml")
    os.close(fd)
    tmp_path = Path(tmp)
    try:
        tmp_path.write_text(yaml.safe_dump(raw2, allow_unicode=True, sort_keys=False),
                            encoding="utf-8")
        try:
            load_domain(tmp_path)
        except SemanticError as e:
            raise EditorError(f"语义校验未通过: {e}") from e
    finally:
        tmp_path.unlink(missing_ok=True)
    return raw2


def save_with_backup(path: Path | str, raw: dict) -> tuple[Path, str]:
    """先备份再落盘；返回 (备份路径, 新版本号)。"""
    path = Path(path)
    backup_dir = path.parent.parent / "data" / "domain_backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = backup_dir / f"{path.stem}-{stamp}.yaml"
    shutil.copy2(path, backup)
    if not raw.get("version_tag"):
        raw = {**raw, "version_tag": next_version_tag()}
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False),
                    encoding="utf-8")
    return backup, str(raw["version_tag"])

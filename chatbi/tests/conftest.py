from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from chatbi.engine import ReadOnlyEngine            # noqa: E402
from chatbi.metamodel import load_domain            # noqa: E402
from chatbi.permissions import PermissionService, Principal  # noqa: E402

TODAY = date(2026, 8, 25)
JULY = ("2026-07-01", "2026-07-31")


@pytest.fixture()
def scratch():
    """工作区内临时目录（沙盒禁止写系统 Temp），测试后清理。"""
    import shutil
    d = ROOT / ".test_tmp"
    d.mkdir(exist_ok=True)
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture(scope="session")
def domain():
    return load_domain(ROOT / "semantic" / "sales_domain.yaml")


@pytest.fixture(scope="session")
def engine():
    return ReadOnlyEngine(ROOT / "data" / "sales.db")


@pytest.fixture()
def perms(domain, engine):
    return PermissionService(domain, query_fn=engine.run)


@pytest.fixture()
def hq(perms):
    return perms.take_snapshot(Principal("u_hq", roles=("hq_analyst",), clearance="internal"))


@pytest.fixture()
def finance(perms):
    return perms.take_snapshot(Principal("u_fin", roles=("hq_analyst", "finance"), clearance="confidential"))


@pytest.fixture()
def east(perms):
    return perms.take_snapshot(Principal("u_east", roles=("regional_manager",),
                                         attributes={"regions": ("华东",)}, clearance="internal"))

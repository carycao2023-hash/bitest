"""权限引擎测试：fail-closed、参数化绑定、快照、值域收窄（第二轮 #2/#23、第三轮 #21）。"""
import pytest

from chatbi.permissions import PermissionDenied, Principal


def test_fail_closed_no_policy(perms):
    snap = perms.take_snapshot(Principal("u_x", roles=("nobody",)))
    with pytest.raises(PermissionDenied) as e:
        perms.resolve_rls("dwd_order_detail", snap)
    assert "no_policy" in e.value.code


def test_fail_closed_missing_attribute(perms):
    snap = perms.take_snapshot(Principal("u_x", roles=("regional_manager",)))
    with pytest.raises(PermissionDenied) as e:
        perms.resolve_rls("dwd_order_detail", snap)
    assert e.value.code == "missing_attribute"


def test_predicate_injection_whitelist(perms):
    snap = perms.take_snapshot(Principal("u_x", roles=("regional_manager",),
                                         attributes={"regions": ("华东'; DROP TABLE dwd_order_detail;--",)}))
    with pytest.raises(PermissionDenied) as e:
        perms.resolve_rls("dwd_order_detail", snap)
    assert e.value.code == "predicate_injection"


def test_rls_parameterized(perms, east):
    """谓词以占位符 + 绑定参数形式输出，属性值不拼进 SQL 文本（第二轮 #2）。"""
    binding = perms.resolve_rls("dwd_order_detail", east)
    assert binding.sql == "region IN (?)"
    assert binding.params == ("华东",)
    assert "华东" not in binding.sql


def test_snapshot_fingerprint_changes_with_attributes(perms):
    a = perms.take_snapshot(Principal("u", roles=("regional_manager",), attributes={"regions": ("华东",)}))
    b = perms.take_snapshot(Principal("u", roles=("regional_manager",), attributes={"regions": ("华南",)}))
    assert a.fingerprint != b.fingerprint


def test_snapshot_expiry(perms):
    snap = perms.take_snapshot(Principal("u_hq", roles=("hq_analyst",)))
    import time
    object.__setattr__(snap, "issued_at", time.time() - 120)
    with pytest.raises(PermissionDenied) as e:
        perms.require_fresh(snap)
    assert e.value.code == "snapshot_expired"


def test_value_domain_narrowing(perms, east, hq):
    region = perms.domain.dimensions["region"]
    assert perms.visible_values(region, east) == ["华东"]
    assert set(perms.visible_values(region, hq)) == {"华东", "华南", "华北", "西南"}


def test_out_of_scope_value_uniform_message(perms, east):
    """越权值统一话术，不泄露存在性、不做模糊提示（第三轮 #21）。"""
    province = perms.domain.dimensions["province"]
    with pytest.raises(PermissionDenied) as e:
        perms.resolve_filter_value(province, "广东", east)
    assert str(e.value.message) == "在您的权限范围内无匹配值"


def test_fuzzy_within_visible(perms, east):
    region = perms.domain.dimensions["region"]
    assert perms.resolve_filter_value(region, "华东区", east) == "CONFIRM:华东"


def test_value_mapping_expansion_narrowed(perms, east, hq):
    province = perms.domain.dimensions["province"]
    assert perms.expand_value_mapping(province, "江浙沪", hq) == ["上海", "江苏", "浙江"]
    assert perms.expand_value_mapping(province, "江浙沪", east) == ["上海", "江苏", "浙江"]
    # 华南经理：江浙沪全部越权 → 统一话术
    south = perms.take_snapshot(Principal("u_south", roles=("regional_manager",),
                                          attributes={"regions": ("华南",)}))
    with pytest.raises(PermissionDenied):
        perms.expand_value_mapping(province, "江浙沪", south)


def test_clearance_and_sensitivity_propagation(perms, hq, finance):
    # cost 为 confidential：internal 用户被拒（资产权限）
    with pytest.raises(PermissionDenied) as e:
        perms.check_asset("cost", hq)
    assert e.value.code == "clearance"
    # gross_margin_rate 依赖 cost，敏感度沿表达式传播（第二轮 #7）
    with pytest.raises(PermissionDenied):
        perms.check_asset("gross_margin_rate", hq)
    perms.check_asset("gross_margin_rate", finance)  # finance 通过
    perms.check_asset("sales_amount", hq)            # internal 指标通过

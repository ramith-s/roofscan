import pandas as pd
import pytest

from roofscan.sharing import sharing_plan


def _plan(gen, cons):
    ids = [f"u{i}" for i in range(len(gen))]
    return sharing_plan(pd.Series(gen, index=ids), pd.Series(cons, index=ids))


def test_surplus_flows_to_units_short_of_power_and_balances():
    plan = _plan([1000, 0, 200], [200, 500, 300])
    t = plan["totals"]
    # u0 has 800 surplus; u1 needs 500, u2 needs 100 -> all 600 shared, 200 exported
    assert t["shared_kwh"] == pytest.approx(600)
    assert t["grid_export_kwh"] == pytest.approx(200)
    assert t["grid_import_kwh"] == pytest.approx(0)
    flows = {(f["from"], f["to"]): f["kwh_per_year"] for f in plan["flows"]}
    assert flows[("u0", "u1")] == pytest.approx(500)
    assert flows[("u0", "u2")] == pytest.approx(100)
    roles = {u["building_id"]: u["role"] for u in plan["units"]}
    assert roles == {"u0": "supplier", "u1": "receiver", "u2": "receiver"}


def test_scarce_surplus_is_split_by_need():
    plan = _plan([300, 0, 0], [100, 300, 100])
    units = {u["building_id"]: u for u in plan["units"]}
    assert units["u1"]["receives_kwh"] == pytest.approx(150)  # 3/4 of 200
    assert units["u2"]["receives_kwh"] == pytest.approx(50)
    assert plan["totals"]["grid_import_kwh"] == pytest.approx(200)


def test_energy_is_conserved_for_every_unit():
    plan = _plan([500, 120, 0, 900], [100, 400, 250, 300])
    for u in plan["units"]:
        assert u["self_use_kwh"] + u["gives_kwh"] + u["grid_export_kwh"] == pytest.approx(
            u["generation_kwh"], abs=0.2
        )
        assert u["self_use_kwh"] + u["receives_kwh"] + u["grid_import_kwh"] == pytest.approx(
            u["consumption_kwh"], abs=0.2
        )
    given = sum(u["gives_kwh"] for u in plan["units"])
    received = sum(u["receives_kwh"] for u in plan["units"])
    assert given == pytest.approx(received, abs=0.5)

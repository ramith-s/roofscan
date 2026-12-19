"""Cluster sharing plan: which units could supply solar to which others.

This is the bridge to SolarShare. Each unit first uses its own rooftop generation
(self-use). Units with surplus put it in a shared pool; units with a shortfall draw
from the pool in proportion to their shortfall. Flows between pairs follow the same
proportions, so every unit of surplus is traced to a receiver.

Limitation (stated in the output): this works on yearly totals. Real sharing also
depends on timing (solar is daytime-only, night shifts need grid power), which
SolarShare's allocation handles at a finer time step.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

SCHEMA_VERSION = 1
MIN_FLOW_KWH = 1.0


def sharing_plan(generation_kwh: pd.Series, consumption_kwh: pd.Series) -> dict:
    """Build the plan from yearly generation and consumption per unit (same index)."""
    ids = consumption_kwh.index.intersection(generation_kwh.index)
    gen = generation_kwh.reindex(ids).fillna(0.0).clip(lower=0.0).astype(float)
    cons = consumption_kwh.reindex(ids).fillna(0.0).clip(lower=0.0).astype(float)

    self_use = np.minimum(gen, cons)
    surplus = gen - self_use
    deficit = cons - self_use
    pool = float(surplus.sum())
    need = float(deficit.sum())
    shared = min(pool, need)

    gives = surplus * (shared / pool) if pool > 0 else surplus * 0.0
    receives = deficit * (shared / need) if need > 0 else deficit * 0.0

    flows = []
    if shared > 0:
        for i in surplus[surplus > 0].index:
            for j in deficit[deficit > 0].index:
                kwh = surplus[i] / pool * deficit[j] / need * shared
                if kwh >= MIN_FLOW_KWH:
                    flows.append({"from": str(i), "to": str(j), "kwh_per_year": round(kwh, 1)})
    flows.sort(key=lambda f: -f["kwh_per_year"])

    units = []
    for b in ids:
        units.append(
            {
                "building_id": str(b),
                "generation_kwh": round(gen[b], 1),
                "consumption_kwh": round(cons[b], 1),
                "self_use_kwh": round(self_use[b], 1),
                "gives_kwh": round(gives[b], 1),
                "receives_kwh": round(receives[b], 1),
                "grid_import_kwh": round(deficit[b] - receives[b], 1),
                "grid_export_kwh": round(surplus[b] - gives[b], 1),
                "role": "supplier"
                if gives[b] > MIN_FLOW_KWH
                else "receiver"
                if receives[b] > MIN_FLOW_KWH
                else "self",
            }
        )

    total_cons = float(cons.sum())
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "basis": "yearly totals (does not model day/night timing)",
        "totals": {
            "generation_kwh": round(float(gen.sum()), 1),
            "consumption_kwh": round(total_cons, 1),
            "self_use_kwh": round(float(self_use.sum()), 1),
            "shared_kwh": round(shared, 1),
            "grid_export_kwh": round(pool - shared, 1),
            "grid_import_kwh": round(need - shared, 1),
            "solar_share_of_demand": round((float(self_use.sum()) + shared) / total_cons, 4)
            if total_cons > 0
            else None,
            "suppliers": sum(1 for u in units if u["role"] == "supplier"),
            "receivers": sum(1 for u in units if u["role"] == "receiver"),
        },
        "units": units,
        "flows": flows,
    }

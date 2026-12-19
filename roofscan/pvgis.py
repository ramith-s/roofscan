"""Yearly solar yield from PVGIS (EU Joint Research Centre), free and worldwide.

One call per estate is enough: every roof in a ~1 km estate sees the same climate, so
we ask PVGIS for the yearly output of 1 kWp at the estate centre (optimal tilt) and
scale by each roof's kWp.
"""

from __future__ import annotations

import requests

PVGIS_URL = "https://re.jrc.ec.europa.eu/api/v5_3/PVcalc"
DEFAULT_SYSTEM_LOSS = 14.0  # % cable, inverter, soiling losses (PVGIS default)


def request_params(lat: float, lon: float, loss: float = DEFAULT_SYSTEM_LOSS) -> dict:
    return {
        "lat": round(lat, 5),
        "lon": round(lon, 5),
        "peakpower": 1,
        "loss": loss,
        "optimalangles": 1,
        "outputformat": "json",
    }


def parse_response(data: dict) -> dict:
    """Pull the yearly kWh per kWp and the chosen tilt/azimuth out of a PVcalc response."""
    try:
        e_y = float(data["outputs"]["totals"]["fixed"]["E_y"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Unexpected PVGIS response: no outputs.totals.fixed.E_y") from exc
    inputs = data.get("inputs", {})
    fixed = inputs.get("mounting_system", {}).get("fixed", {})
    return {
        "specific_yield_kwh_per_kwp": round(e_y, 1),
        "tilt_deg": fixed.get("slope", {}).get("value"),
        "azimuth_deg": fixed.get("azimuth", {}).get("value"),
        "radiation_db": inputs.get("meteo_data", {}).get("radiation_db"),
    }


def fetch_specific_yield(
    lat: float, lon: float, loss: float = DEFAULT_SYSTEM_LOSS, timeout: float = 60.0
) -> dict:
    resp = requests.get(PVGIS_URL, params=request_params(lat, lon, loss), timeout=timeout)
    resp.raise_for_status()
    out = parse_response(resp.json())
    out["source"] = f"PVGIS 5.3 PVcalc at ({lat:.4f}, {lon:.4f}), loss {loss}%"
    return out

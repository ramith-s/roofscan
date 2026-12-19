"""Estate configuration and on-disk layout.

Each estate lives in ``data/estates/<estate_id>/``::

    estate.json          settings (bounding box, composite dates, solar yield)
    buildings.geojson    footprints + satellite features (written by ``roofscan fetch``)
    labels.csv           roof materials labelled by hand (written by the labelling page)
    consumption.csv      optional yearly electricity use per unit (kWh)
    model/               trained classifier + metrics.json
    results.csv          per-roof material, kWp and yearly kWh (written by ``roofscan run``)
    summary.json         estate totals
    sharing_plan.json    who could supply whom (input for SolarShare)
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

MATERIALS: tuple[str, ...] = ("rcc", "metal", "asbestos", "other")

MATERIAL_NAMES: dict[str, str] = {
    "rcc": "RCC (concrete) roof",
    "metal": "Metal sheet roof",
    "asbestos": "Asbestos cement sheet",
    "other": "Other / tiled roof",
}


def default_data_dir() -> Path:
    env = os.environ.get("ROOFSCAN_DATA")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent.parent / "data"


@dataclass
class Estate:
    id: str
    name: str
    bbox: list[float]  # [west, south, east, north] in degrees (WGS84)
    synthetic: bool = False
    description: str = ""
    composite_start: str = "2026-01-01"  # dry-season window: fewer clouds over Coimbatore
    composite_end: str = "2026-04-30"
    min_building_confidence: float = 0.70
    specific_yield_kwh_per_kwp: float | None = None
    specific_yield_source: str | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def center(self) -> tuple[float, float]:
        """(lon, lat) of the bounding-box centre."""
        w, s, e, n = self.bbox
        return ((w + e) / 2.0, (s + n) / 2.0)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Estate:
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass(frozen=True)
class EstatePaths:
    root: Path

    @property
    def estate_json(self) -> Path:
        return self.root / "estate.json"

    @property
    def buildings(self) -> Path:
        return self.root / "buildings.geojson"

    @property
    def labels(self) -> Path:
        return self.root / "labels.csv"

    @property
    def consumption(self) -> Path:
        return self.root / "consumption.csv"

    @property
    def model_dir(self) -> Path:
        return self.root / "model"

    @property
    def model_file(self) -> Path:
        return self.model_dir / "model.joblib"

    @property
    def metrics(self) -> Path:
        return self.model_dir / "metrics.json"

    @property
    def results(self) -> Path:
        return self.root / "results.csv"

    @property
    def summary(self) -> Path:
        return self.root / "summary.json"

    @property
    def sharing_plan(self) -> Path:
        return self.root / "sharing_plan.json"


def estate_paths(estate_id: str, data_dir: Path | None = None) -> EstatePaths:
    base = data_dir or default_data_dir()
    return EstatePaths(base / "estates" / estate_id)


def load_estate(paths: EstatePaths) -> Estate:
    if not paths.estate_json.exists():
        raise FileNotFoundError(f"No estate.json in {paths.root}")
    return Estate.from_dict(json.loads(paths.estate_json.read_text(encoding="utf-8")))


def save_estate(estate: Estate, paths: EstatePaths) -> None:
    paths.root.mkdir(parents=True, exist_ok=True)
    paths.estate_json.write_text(json.dumps(estate.to_dict(), indent=2) + "\n", encoding="utf-8")


def list_estates(data_dir: Path | None = None) -> list[str]:
    base = (data_dir or default_data_dir()) / "estates"
    if not base.exists():
        return []
    return sorted(p.name for p in base.iterdir() if (p / "estate.json").exists())

"""FastAPI backend for the RoofScan map app.

Set ``ROOFSCAN_READONLY=1`` for a public demo: labelling and training are switched off.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from shapely.geometry import mapping

from . import __version__, pipeline
from .config import (
    MATERIAL_NAMES,
    MATERIALS,
    default_data_dir,
    estate_paths,
    list_estates,
    load_estate,
)
from .model import NotEnoughLabels
from .solar import DEFAULT_ASSUMPTIONS

FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"


class LabelIn(BaseModel):
    material: str | None


def _clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "item"):
        value = value.item()
        if isinstance(value, float) and not math.isfinite(value):
            return None
    return value


def create_app(data_dir: Path | None = None, readonly: bool | None = None) -> FastAPI:
    data_dir = data_dir or default_data_dir()
    if readonly is None:
        readonly = os.environ.get("ROOFSCAN_READONLY", "") not in ("", "0", "false")
    app = FastAPI(title="RoofScan", version=__version__)

    def paths_for(estate_id: str):
        if estate_id not in list_estates(data_dir):
            raise HTTPException(404, f"Unknown estate '{estate_id}'")
        return estate_paths(estate_id, data_dir)

    def require_writable():
        if readonly:
            raise HTTPException(403, "This demo is read-only.")

    @app.get("/api/health")
    def health():
        return {"ok": True, "version": __version__, "readonly": readonly}

    @app.get("/api/materials")
    def materials():
        return [
            {
                "id": m,
                "name": MATERIAL_NAMES[m],
                "usable_fraction": DEFAULT_ASSUMPTIONS[m].usable_fraction,
                "m2_per_kwp": DEFAULT_ASSUMPTIONS[m].m2_per_kwp,
                "note": DEFAULT_ASSUMPTIONS[m].note,
            }
            for m in MATERIALS
        ]

    @app.get("/api/estates")
    def estates():
        out = []
        for eid in list_estates(data_dir):
            p = estate_paths(eid, data_dir)
            e = load_estate(p)
            out.append(
                {
                    "id": e.id,
                    "name": e.name,
                    "synthetic": e.synthetic,
                    "description": e.description,
                    "bbox": e.bbox,
                    "has_buildings": p.buildings.exists(),
                    "has_results": p.results.exists(),
                    "has_model": p.model_file.exists(),
                }
            )
        return out

    @app.get("/api/estates/{estate_id}")
    def estate(estate_id: str):
        return load_estate(paths_for(estate_id)).to_dict()

    @app.get("/api/estates/{estate_id}/buildings")
    def buildings(estate_id: str):
        p = paths_for(estate_id)
        try:
            b = pipeline.load_buildings(p)
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        labels = pipeline.read_labels(p)
        results = (
            pd.read_csv(p.results, dtype={"building_id": str}).set_index("building_id")
            if p.results.exists()
            else None
        )
        result_cols = [c for c in pipeline.RESULT_COLUMNS if c not in ("building_id", "label")]
        feats = []
        for bid, row in b.iterrows():
            props = {
                "building_id": bid,
                "area_m2": round(float(row["area_m2"]), 1),
                "label": labels.get(bid),
            }
            if results is not None and bid in results.index:
                r = results.loc[bid]
                for c in result_cols:
                    props[c] = _clean(r[c])
            feats.append(
                {
                    "type": "Feature",
                    "geometry": mapping(row["geometry"]),
                    "properties": {k: _clean(v) for k, v in props.items()},
                }
            )
        return {"type": "FeatureCollection", "features": feats}

    @app.get("/api/estates/{estate_id}/summary")
    def summary(estate_id: str):
        p = paths_for(estate_id)
        if not p.summary.exists():
            raise HTTPException(404, "No results yet. Run `roofscan run` first.")
        return json.loads(p.summary.read_text())

    @app.get("/api/estates/{estate_id}/metrics")
    def metrics(estate_id: str):
        p = paths_for(estate_id)
        if not p.metrics.exists():
            raise HTTPException(404, "No trained model yet.")
        return json.loads(p.metrics.read_text())

    @app.get("/api/estates/{estate_id}/sharing")
    def sharing(estate_id: str):
        p = paths_for(estate_id)
        if not p.sharing_plan.exists():
            raise HTTPException(404, "No sharing plan (needs consumption.csv and a solar yield).")
        return json.loads(p.sharing_plan.read_text())

    @app.get("/api/estates/{estate_id}/labels")
    def get_labels(estate_id: str):
        return pipeline.read_labels(paths_for(estate_id)).to_dict()

    @app.put("/api/estates/{estate_id}/labels/{building_id}")
    def put_label(estate_id: str, building_id: str, body: LabelIn):
        require_writable()
        p = paths_for(estate_id)
        if body.material is not None and body.material not in MATERIALS:
            raise HTTPException(422, f"material must be one of {list(MATERIALS)} or null")
        pipeline.write_label(p, building_id, body.material)
        return {"building_id": building_id, "material": body.material}

    @app.post("/api/estates/{estate_id}/train")
    def train(estate_id: str):
        require_writable()
        p = paths_for(estate_id)
        try:
            metrics = pipeline.evaluate_and_train(p)
        except NotEnoughLabels as exc:
            raise HTTPException(409, str(exc)) from exc
        summary = pipeline.run(p)
        return {"metrics": metrics, "summary": summary}

    @app.post("/api/estates/{estate_id}/run")
    def run(estate_id: str):
        require_writable()
        return pipeline.run(paths_for(estate_id))

    if FRONTEND_DIST.exists():
        app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            target = FRONTEND_DIST / path
            if path and target.is_file():
                return FileResponse(target)
            return FileResponse(FRONTEND_DIST / "index.html")

    return app


app = create_app()

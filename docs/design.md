# RoofScan design notes

## Intent

SolarShare (my final-year project) plans shared rooftop solar across an MSME cluster.
It needs to know, for every unit in an estate, how much solar its roof can carry. Doing
that by site visits doesn't scale. RoofScan estimates it from free satellite data, and
the part I own is a roof-material classifier tuned to Indian industrial roofs.

## Goals

- Per-roof material, usable area, kW and yearly kWh for a whole estate.
- A sharing plan SolarShare can read (`sharing_plan.json`).
- Honest evaluation: spatial cross-validation and a baseline, published with the model.
- Runs on free data and free compute.

## Non-goals

- Installer-grade design (panel layouts, structural checks, wiring).
- Detecting water tanks or stair rooms directly: needs sharp imagery we can't use (below).
- Time-of-day energy matching (that is SolarShare's job).

## Approaches considered

| Approach | Why not chosen |
|---|---|
| Segment roofs and obstructions on Google Maps satellite tiles | Google Maps Platform terms forbid tracing features from its imagery and using it to train or test ML models. |
| Same, on Esri World Imagery | Esri allows automated extraction only for non-commercial use, only inside ArcGIS. Our own PyTorch/scikit-learn model outside ArcGIS isn't allowed. |
| Own drone imagery | Sharpest and fully ours, but drone flights need registration and permitted zones, and collection is slow. |
| **Open data: Sentinel-2 + Open Buildings (chosen)** | Free, legal and reproducible. 10 m pixels can't see tanks, but large MSME sheds span many pixels and roof materials differ clearly in short-wave infrared. |

## Architecture

1. `fetch.py` runs on Earth Engine and returns one row per building: footprint,
   confidence, height, and per-band mean and standard deviation.
2. `features.py` adds spectral indices (NDVI, NDBI, brightness, SWIR ratio, red/blue,
   NIR/red) and shape (log area, compactness, elongation).
3. `model.py` compares a majority baseline, logistic regression, random forest and
   gradient boosting with `StratifiedGroupKFold` over 150 m spatial blocks, picks the
   best macro-F1, refits on all labels and saves metrics, a confusion matrix and
   permutation importances.
4. `solar.py` applies per-material assumptions, subtracts winter shading from taller
   neighbours (simple solar geometry plus shapely shadow polygons), and converts to kW.
5. `pvgis.py` gets one yearly kWh-per-kW value for the estate.
6. `sharing.py` builds the proportional sharing plan with pairwise flows.
7. `api.py` + `frontend/` show it on a map and let me label roofs with the keyboard.

Hand labels always override model predictions for that roof.

## Decisions I made, and why

- **Macro-F1 for model selection**, because asbestos roofs are rare but matter most.
- **Spatial blocks of 150 m**, roughly a block of plots. Smaller blocks leak; larger
  ones leave too few folds on an 88-acre estate.
- **Asbestos counted as zero** with a separate "if re-roofed" number, so the estate
  total is achievable without unsafe installs.
- **Winter-solstice shading** is pessimistic on purpose: better to under-promise.
- **No GeoPandas**: a local metric projection is accurate enough over 1 km and keeps
  installs light.

## Left to do

- Fetch SIDCO Kurichi, label 300+ roofs, publish real metrics.
- Collect real yearly consumption per unit (SolarShare survey or EB bills).
- Optional: try a small neural net on the per-pixel band values once labels exist.

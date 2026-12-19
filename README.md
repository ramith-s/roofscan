# RoofScan

**Rooftop solar planning for MSME industrial estates, built from free satellite data.**

RoofScan takes every building in an industrial estate, works out what its roof is made
of (RCC concrete, metal sheet, asbestos sheet or tiles), how much of it can carry solar
panels, and how many kW and kWh a year that gives. It then plans how units with spare
rooftop power could share it with neighbours. That sharing plan is the input for
**SolarShare**, my final-year project on shared solar for MSME clusters.

The first real target is **SIDCO Industrial Estate, Kurichi (Coimbatore)**. The repo also
ships a clearly synthetic sample estate so the app runs with no setup.

![RoofScan on the synthetic sample estate: roofs coloured by material, asbestos roofs striped](docs/img/sample-material.png)

## Why not just use Google's Solar API?

Google's Solar API already estimates rooftop solar for Indian homes. RoofScan does the
parts it doesn't:

- **Whole-cluster planning.** Google rates one building at a time. RoofScan totals an
  estate and works out which units could supply which others, the core idea of
  SolarShare.
- **Indian industrial roofs.** Asbestos cement sheds are common in older MSME estates and
  shouldn't be drilled for panels. RoofScan flags them, counts them as zero, and shows
  how much capacity re-roofing would unlock.
- **Open and reproducible.** Every input is free open data, the model is mine and
  inspectable, and anyone can rerun the pipeline on another estate.

## How it works

```mermaid
flowchart LR
  OB[Google Open Buildings<br/>footprints + heights] --> F
  S2[Sentinel-2<br/>dry-season composite] --> F
  F[roofscan fetch<br/>Earth Engine] --> B[buildings.geojson<br/>one row per roof]
  L[Hand labels<br/>labelling page] --> T
  B --> T[roofscan train<br/>spatial cross-validation]
  T --> M[Roof-material model]
  B --> R[roofscan run]
  M --> R
  P[PVGIS<br/>kWh per kW] --> R
  C[consumption.csv] --> R
  R --> O1[results.csv<br/>material, kW, kWh, flags]
  R --> O2[sharing_plan.json<br/>for SolarShare]
  O1 --> UI[Map app<br/>FastAPI + React]
  O2 --> UI
```

1. **Fetch** (Google Earth Engine): Open Buildings v3 footprints, building heights from
   Open Buildings 2.5D Temporal, and a cloud-masked January–April Sentinel-2 median
   composite. For each footprint it keeps the mean and spread of six bands (blue, green,
   red, near-infrared, two short-wave infrared).
2. **Label**: click roofs on the map and press `M`, `R`, `A` or `O`. Labels are saved to
   `labels.csv`.
3. **Train**: 22 features per roof (bands, spectral indices, size, shape, height). Four
   models are compared with **spatial cross-validation**: whole 150 m blocks are held out
   together, so the score reflects roofs the model has never seen nearby. A
   majority-class baseline is always reported alongside.
4. **Estimate**: usable area per material, minus shade cast by taller neighbours at
   9:00, 12:00 and 15:00 on the winter solstice (longest shadows of the year), divided by
   the roof area each kW needs. Yearly kWh comes from one PVGIS call per estate.
5. **Share**: each unit uses its own solar first. Surplus goes to a pool that is split
   among units with a shortfall, in proportion to their shortfall.

## Status

| Estate | Data | Model | Results |
|---|---|---|---|
| `sample-estate` | Synthetic (made up, not a real place) | Trained on 81 synthetic labels | Yes |
| `sidco-kurichi` | Configured, ready to fetch | Needs hand labels | After labelling |

The sample-estate scores below come from **synthetic data** and only show that the
pipeline works end to end. They say nothing about real-world accuracy. Real SIDCO Kurichi
results will replace them once the roofs are labelled.

| Model (sample estate, spatial CV) | Macro-F1 | Accuracy |
|---|---|---|
| Majority-class baseline | 0.15 | 0.45 |
| Logistic regression (selected) | 0.88 | 0.90 |
| Random forest | 0.82 | 0.86 |
| Gradient boosting | 0.70 | 0.79 |

## Quick start (sample estate)

```bash
git clone https://github.com/ramith-s/roofscan && cd roofscan
pip install -e ".[dev]"
roofscan sample                    # write the synthetic estate
roofscan train sample-estate       # spatial CV report + saved model
roofscan run sample-estate         # roofs, kW, kWh, sharing plan

cd frontend && npm ci && npm run build && cd ..
roofscan serve                     # open http://127.0.0.1:8000
```

## Running it on SIDCO Kurichi

1. Open `notebooks/fetch_estate.ipynb` in Google Colab. It signs in to Earth Engine (free
   for non-commercial use), runs `roofscan fetch sidco-kurichi` and `roofscan pvgis
   sidco-kurichi`, and gives you a zip of the estate folder.
2. Unzip it into `data/estates/sidco-kurichi/` locally, then run `roofscan serve`.
3. Switch the background to **Satellite photo**, turn on **Keyboard labelling** and label
   roofs. See [docs/labelling-guide.md](docs/labelling-guide.md). Aim for 300+ roofs with
   30+ of each material, spread across the estate.
4. Click **Retrain with my labels**, or run `roofscan train sidco-kurichi && roofscan
   run sidco-kurichi`.
5. Optional: add `consumption.csv` (`building_id,annual_kwh`) to get the sharing plan.

## Planning assumptions

| Roof | Usable share | m² per kW | Why |
|---|---|---|---|
| Metal sheet | 75% | 7 | Panels mounted flush on the sheets, little spacing |
| RCC concrete | 60% | 10 | Tilted rows need spacing; tanks, stairs and parapets take space |
| Tiles / other | 50% | 10 | Conservative |
| Asbestos sheet | 0% | (7 if re-roofed) | Fragile and hazardous to drill; flagged instead |

About 10 m² per kW on flat roofs follows the common Indian "100 sq ft per kW" rule of
thumb. These are planning estimates, not an installer's survey. They live in
`roofscan/solar.py` and are easy to change.

## Limitations

- Sentinel-2 pixels are 10 m, so small roofs mix with roads and trees. The model leans
  on size and height for those. Water tanks and stair rooms can't be seen directly, so
  they're covered by the usable-share assumption.
- Footprints come from 2023 imagery; newer buildings are missing.
- Shading uses footprint heights and the winter sun only (pessimistic). Trees and
  parapets aren't modelled.
- The sharing plan works on yearly totals. Day/night timing is left to SolarShare's
  finer-grained allocation.

## Project layout

```
roofscan/          Python package
  fetch.py         Earth Engine download (footprints, heights, Sentinel-2 stats)
  features.py      22 per-roof features
  model.py         spatial CV, model selection, prediction
  solar.py         sun position, shading, usable area, kW
  pvgis.py         yearly kWh per kW from PVGIS
  sharing.py       cluster sharing plan for SolarShare
  pipeline.py      steps that read/write an estate folder
  api.py           FastAPI backend
  cli.py           `roofscan` command
frontend/          React + TypeScript + Leaflet map app
notebooks/         Colab notebook for the Earth Engine fetch
data/estates/      one folder per estate
docs/              design notes, labelling guide, project walkthrough
tests/             pytest suite (solar geometry, model, sharing, API, data parsing)
```

## Data and credits

- Building footprints: [Google Open Buildings v3](https://sites.research.google/open-buildings/) (CC BY 4.0 / ODbL).
- Building heights: Google Open Buildings 2.5D Temporal.
- Imagery: Copernicus Sentinel-2 data, processed by ESA.
- Solar yield: [PVGIS](https://joint-research-centre.ec.europa.eu/photovoltaic-geographical-information-system-pvgis_en), European Commission Joint Research Centre.
- Map tiles in the app: © OpenStreetMap contributors. The satellite background (Esri World
  Imagery) is for looking at roofs while labelling; it is never downloaded or fed to the model.
- SIDCO Kurichi location: Tamil Nadu Pollution Control Board CEPI report (2020).

MIT licence. Built by [Ramith S](https://github.com/ramith-s).

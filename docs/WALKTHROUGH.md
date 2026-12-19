# RoofScan: interview walkthrough

Use this to explain the project in your own words. Read the code alongside it; every
answer points to the file where it happens.

## 30-second version

"RoofScan maps every roof in an MSME industrial estate and estimates how much solar it
can carry. It pulls building footprints and heights from Google's Open Buildings and
Sentinel-2 satellite data through Earth Engine. Then a classifier I trained on my own
hand labels tells RCC, metal, asbestos and tiled roofs apart. Each material has a usable
share; I subtract winter shading from taller neighbours and get kW and yearly kWh from
PVGIS. Finally it builds a sharing plan, which units can supply which, and that feeds my
final-year project SolarShare. I evaluate with spatial cross-validation so the score
isn't inflated by neighbouring roofs."

## The pieces

**Data (`roofscan/fetch.py`).** One Earth Engine query per estate. Footprints come from
Open Buildings v3 (confidence ≥ 0.70). The Sentinel-2 composite is the median of
January–April scenes with clouds masked using the scene-classification band (SCL). For
each footprint I reduce six bands to mean and standard deviation, and building height to
its median. Only one row per building comes back, so it runs in seconds.

**Features (`roofscan/features.py`).** 22 numbers per roof: 12 band statistics, 6
indices (NDVI for vegetation mixing, NDBI for built-up, brightness, SWIR12/SWIR11,
red/blue for clay tiles, NIR/red) and 4 shape values (log area, compactness, elongation,
height). Missing values stay NaN; the models impute or handle them.

**Model (`roofscan/model.py`).**
- Four candidates: majority baseline, logistic regression, random forest, histogram
  gradient boosting, all with balanced class weights.
- `StratifiedGroupKFold` with groups = 150 m spatial blocks.
- Selection by macro-F1 (treats rare asbestos as important as common RCC).
- Saved with metrics, per-class precision and recall, confusion matrix and permutation
  importance.

**Solar (`roofscan/solar.py`).** Sun position from declination and hour angle. For each
roof, neighbours within 80 m that are taller cast a shadow polygon (footprint swept
away from the sun by height difference / tan(elevation)). Shaded share is averaged over
9:00, 12:00 and 15:00 on 21 December. Usable area = footprint × material share × (1 −
shade); kW = usable area ÷ m² per kW.

**Sharing (`roofscan/sharing.py`).** Self-use first, then pooled surplus split by
shortfall. Pairwise flow i→j = surplusᵢ/pool × shortfallⱼ/total shortfall × shared. Tests
check that energy balances for every unit.

**App (`roofscan/api.py`, `frontend/`).** FastAPI serves GeoJSON; React + TypeScript +
Leaflet draws roofs coloured by material, capacity or sharing role. Keyboard labelling
writes `labels.csv`; "Retrain" runs train + run.

## Questions you'll probably get

**Why not use Google's Solar API?** It's per building and residential-focused. I needed
a whole-cluster plan, special handling for asbestos sheds, and an open pipeline I could
rerun and inspect.

**Why not a CNN on sharp satellite images?** I checked the terms: Google forbids using
its imagery to train or test ML, and Esri allows it only inside ArcGIS. Sentinel-2 is
open and has SWIR bands, which separate materials well even at 10 m. Big MSME sheds span
many pixels.

**Why spatial cross-validation?** Neighbouring roofs share pixels and are often built
alike. A random split puts near-duplicates in train and test and inflates the score. Holding
out whole blocks simulates mapping a new part of the estate.

**Why macro-F1, not accuracy?** RCC dominates. A model that always says RCC gets decent
accuracy and is useless. The baseline row in the metrics shows exactly that.

**Why is asbestos zero kW?** Asbestos cement sheets crack and release fibres when
drilled or walked on. Counting them would overstate what's safely installable, so I flag
them and report "extra kW if re-roofed" separately.

**What would you do next?** More labels and a site visit for ground truth; per-pixel
models; monthly PVGIS output so SolarShare can match daytime demand; real consumption
data from the estate association.

**What was hard?** Data licensing changed the whole design (see `docs/design.md`).
Also, shadows: getting azimuth right (morning sun in the south-east in December) and
testing it (`tests/test_solar.py`).

## Honest status

The sample estate is synthetic, so its 0.88 macro-F1 only shows the pipeline works. Quote
real numbers only after labelling SIDCO Kurichi and running `roofscan train`.

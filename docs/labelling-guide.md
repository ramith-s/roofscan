# Labelling guide

Good labels matter more than the model. Aim for **300+ roofs**, with **30+ of each
material**, spread over the whole estate (spatial cross-validation holds out whole
blocks, so labels bunched in one corner give a weak score).

## How to label

1. `roofscan serve`, open http://127.0.0.1:8000 and pick the estate.
2. Set the background to **Satellite photo** and zoom in.
3. Turn on **Keyboard labelling**. Click a roof, then press:

| Key | Material | What it usually looks like from above |
|---|---|---|
| `M` | Metal sheet | Long, low sheds; bright white/silver or coloured (blue, green, red); fine ridges; very uniform |
| `R` | RCC concrete | Flat, grey to dark-stained; water tanks (black circles), stair rooms, parapet edges |
| `A` | Asbestos sheet | Mid-grey corrugated sheets, often patchy or darkened with age; common on older sheds |
| `O` | Tiles or other | Red-brown Mangalore tiles, mixed or unclear materials |
| `X` | Clear the label | |
| `N` | Jump to the next unlabelled roof | |

If you can't tell, skip the roof (press `N`). A wrong label hurts more than a missing one.

## Checking labels on the ground

SIDCO Kurichi is in Coimbatore, so a short visit can confirm uncertain roofs,
especially asbestos vs. grey-painted metal. Note the building on the map and label it
after the visit.

## About the satellite background

The satellite background in the app is Esri World Imagery, shown only so you can look
at roofs while labelling by hand. RoofScan never downloads it or feeds it to the model.
The model only sees Sentinel-2 data and Open Buildings heights.

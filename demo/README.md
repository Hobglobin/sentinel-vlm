# Forest change plot check (demo)

A static page that shows the model checking plots for forest loss and gain between the end of 2020 and 2025, in the Côte d'Ivoire / Ghana cocoa belt and in Riau / Jambi, Sumatra. Everything is precomputed; the page itself runs no model.

The built page is included in `demo/site/` (36 plots, about 6.5 MB) and hosted as a Hugging Face Space: [sambit9238/sentinel-vlm-demo](https://huggingface.co/spaces/sambit9238/sentinel-vlm-demo). To view it locally: `python -m http.server -d demo/site 8000`, then open http://localhost:8000. The steps below rebuild it from scratch.

Research use only, like the rest of this repository. Verdicts are screening aids, not determinations.

## Steps

```bash
# 1. Hansen/UMD Global Forest Change v1.12 loss-year tiles (CC BY 4.0), about 260 MB
mkdir -p demo/ref
for t in 10N_010W 10N_100E 00N_100E; do
  curl -L -o demo/ref/lossyear_$t.tif \
    https://storage.googleapis.com/earthenginepartners-hansen/GFC-2024-v1.12/Hansen_GFC-2024-v1.12_lossyear_$t.tif
done

# 2. Pick plots from ESA WorldCover 2020 and Hansen (loss, stable forest, non-forest), then add regrowth candidates
python demo/select_plots.py
python demo/select_plots.py --add-regrowth

# 3. Fetch Sentinel-2 L1C (Earth Search + Google Cloud public bucket) and Sentinel-1 RTC (Planetary Computer)
python demo/fetch.py

# 4. Run DOFA + the released checkpoint, render images (PNG), write demo/site/data.json
#    (the committed page uses JPEG copies of the satellite views to keep the repo small)
python demo/infer.py

# 5. Serve the page
python -m http.server -d demo/site 8000
```

`infer.py` expects the run 3 checkpoint at `runs/wc/s2/best` and band statistics at `data/proc_wc/band_stats.json` (see the main README).

## How a verdict is made

- Optical: up to 6 Sentinel-2 L1C scenes per date, masked with the matching Level-2A scene classification (cloud, shadow, cirrus; mask grown by 40 m). Per pixel, the clear observation a third of the way up the blue-reflectance ranking is kept, to suppress haze without picking missed shadows. Baseline 04.00+ products have the 1000 DN offset removed.
- Radar: median of up to 4 Sentinel-1 RTC scenes in dB, minus 1.1 dB as an approximate gamma0-to-sigma0 conversion.
- The model answers presence, dominant-class and forest-share questions for each date separately. A plot is flagged for loss or gain when the expected forest share moves by at least 10 percentage points.

## Limits

- Two single-date answers are compared; there is no change model, so errors on either date add up.
- Haze and thin cloud still get through in some scenes.
- Hansen loss includes plantation harvests that regrow, and its record ends in 2024. There is no public map of forest gain since 2020; gain is checked against a proxy (cleared 2018–2020, open in 2020, no loss since).
- Plots were chosen from public maps, not sampled at random.

## Data credits

Copernicus Sentinel-1 and Sentinel-2 data; ESA WorldCover 2020 v100 (CC BY 4.0, © ESA WorldCover project 2020 / Contains modified Copernicus Sentinel data (2020) processed by ESA WorldCover consortium); Hansen/UMD/Google/USGS/NASA Global Forest Change 2000–2024 v1.12 (CC BY 4.0).

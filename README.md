# CrimePulse AI — Dallas

Streamlit dashboard for Dallas Police reported-crime history and a rolling 7-day, ZIP-level forecast.

```
app.py        UI only (loads ./assets, never trains)
pipeline.py   download -> clean -> rolling-origin backtest -> train -> export ./assets
model.py      prediction code shared by pipeline and app
planner.py    natural-language request planner (regex; optional LLM refines arguments only)
insights.py   turns computed tables into readable statements
tests/        pytest suite (classification, folds, forecast maths, planner, end-to-end on synthetic data)
```

## Run locally
```bash
pip install -r requirements-dev.txt
python pipeline.py all --refresh     # builds ./assets (several minutes)
streamlit run app.py
pytest -q
```

## Deploy
1. Push the repo. The **Refresh** GitHub Action runs daily, retrains and commits `./assets`; Streamlit Cloud redeploys on each push.
2. Alternative: host the asset files elsewhere and set `ASSET_BASE_URL` (secret/env) — the app re-syncs hourly.
3. Optional secrets: `OPENAI_API_KEY` (question parsing only), `SOCRATA_APP_TOKEN` (CI), `CRIMEPULSE_ALLOW_BUILD=1` (permit in-app rebuilds; memory-heavy, not recommended on small hosts).

## Modelling notes
- Reports arrive late, so the newest 14 days are held out. The model forecasts day *t* from features 15–21 days older, and the exported bundle holds the latest mature history, so the window rolls forward each run.
- Candidate models are compared with a 3-fold expanding-window backtest; the winner (by mean Brier on categories) is refit on all data. Both per-category and **Any covered crime** outputs are scored and a calibration table is exported.
- Outputs are the probability of **at least one** report in a ZIP/category/day. The 7-day figure is `1 - Π(1 - pᵢ)` and assumes independent days.
- Dallas PD covers the City of Dallas only; each ZCTA's share inside the city is computed and low-share ZIPs are greyed out by default.

"""CrimePulse AI - Dallas County crime dashboard (single-file edition).

Deploy: put this file and requirements.txt in the repo and point Streamlit Cloud at app.py.
On first start (and whenever the data is stale) the app downloads Dallas Police + Census data,
backtests and trains the models, and caches the results in ./assets.

CLI (optional):  python app.py all --refresh      # build assets locally, then commit ./assets
                 python app.py geography | model
Sections: forecasting model -> request planner -> insights -> data pipeline -> Streamlit UI.
"""
from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import re
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st



# ====================================================================================================
# Forecasting model
# ====================================================================================================

ANY = "Any covered crime"
MATURITY = 14
LAG_MIN = MATURITY + 1          # forecast day 1 -> features are 15 days old
LAG_MAX = MATURITY + 7          # forecast day 7 -> features are 21 days old
HORIZON = 7
LINEAR_COLUMNS = ["p28", "p84", "p365", "count84", "same_weekday"]
MODEL_NAMES = [
    "ZIP annual frequency",
    "Seasonal frequency blend",
    "PCA + logistic regression",
    "Logistic regression",
    "Gradient boosting",
]


def monotone_any(prob: np.ndarray, n_zips: int, n_categories: int) -> np.ndarray:
    """Force P(any crime) >= P(each individual category) for every ZIP/day row."""
    cube = np.asarray(prob, dtype=float).reshape(-1, n_zips, n_categories).copy()
    cube[:, :, -1] = np.maximum(cube[:, :, -1], cube[:, :, :-1].max(axis=2))
    return cube.ravel()


def model_probabilities(name: str, estimator, x: pd.DataFrame) -> np.ndarray:
    """Probability of at least one report for each row of ``x``."""
    if name == "Gradient boosting":
        p = estimator.predict_proba(x)[:, 1]
    elif name in ("Logistic regression", "PCA + logistic regression"):
        p = estimator.predict_proba(x[LINEAR_COLUMNS])[:, 1]
    elif name == "Seasonal frequency blend":
        p = np.clip(0.5 * x.p365 + 0.25 * x.p84 + 0.25 * x.same_weekday, 1e-4, 1 - 1e-4).to_numpy()
    elif name == "ZIP annual frequency":
        p = np.clip(x.p365, 1e-4, 1 - 1e-4).to_numpy()
    else:
        raise ValueError(f"Unknown model: {name}")
    return np.asarray(p, dtype=float)


def forecast_days(bundle: dict) -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp(bundle["window_start"]), pd.Timestamp(bundle["window_end"]), freq="D")


def predict_day(bundle: dict, day) -> pd.DataFrame:
    """Daily probability of >=1 report for every ZIP x category (plus 'Any')."""
    day = pd.Timestamp(day).normalize()
    lag = (day - pd.Timestamp(bundle["mature_through"])).days
    if not LAG_MIN <= lag <= LAG_MAX:
        raise ValueError(
            f"{day:%Y-%m-%d} is outside the supported forecast window "
            f"({pd.Timestamp(bundle['window_start']):%Y-%m-%d} to {pd.Timestamp(bundle['window_end']):%Y-%m-%d})."
        )
    zips = list(bundle["zips"])
    categories = list(bundle["crimes"]) + [ANY]
    n = len(categories)
    rows = len(zips) * n
    inputs = dict(bundle["history"])
    inputs["same_weekday"] = bundle["weekday_history"][day.dayofweek]
    inputs["weekday"] = np.full(rows, day.dayofweek)
    inputs["month"] = np.full(rows, day.month)
    inputs["category"] = np.tile(np.arange(n), len(zips))
    x = pd.DataFrame(inputs)
    x["same_weekday"] = x["same_weekday"].fillna(x["p365"])
    x = x[bundle["input_columns"]]
    p = model_probabilities(bundle["name"], bundle.get("estimator"), x)
    p = monotone_any(p, len(zips), n)
    return pd.DataFrame({"zip": np.repeat(zips, n), "crime": np.tile(categories, len(zips)), "probability": p})


def predict_window(bundle: dict) -> pd.DataFrame:
    """All seven forecast days in one table: zip, crime, date, probability."""
    frames = [predict_day(bundle, d).assign(date=d) for d in forecast_days(bundle)]
    return pd.concat(frames, ignore_index=True)


def window_probability(week: pd.DataFrame) -> pd.DataFrame:
    """Chance of at least one report across the whole window.

    Assumes days are independent given the features: P = 1 - prod(1 - p_day).
    This is an approximation and is labelled as such in the app.
    """
    q = (1.0 - week["probability"]).groupby([week["zip"], week["crime"]]).prod()
    return (1.0 - q).rename("probability").reset_index()


# ====================================================================================================
# Request planner
# ====================================================================================================

PANELS = ["Overview", "Trend analysis", "Breakdown", "Forecast", "AI analyst", "Model quality"]
LAYERS = ["Daily forecast", "7-day forecast", "Historical density", "Historical rate per 1,000"]
MAX_COMPARE = 6
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
SYNONYMS = {
    "car theft": "Motor vehicle theft", "auto theft": "Motor vehicle theft", "vehicle theft": "Motor vehicle theft",
    "stolen car": "Motor vehicle theft", "break-in": "Theft from a vehicle / vehicle parts",
    "car break": "Theft from a vehicle / vehicle parts", "catalytic": "Theft from a vehicle / vehicle parts",
    "dui": "Driving under the influence", "dwi": "Driving under the influence",
    "homicide": "Murder / nonnegligent manslaughter", "murder": "Murder / nonnegligent manslaughter",
    "shooting": "Shooting / firearm discharge", "assault": "Assault / intimidation",
    "drunk": "Public intoxication", "graffiti": "Vandalism",
}
WEEK_RE = re.compile(r"\b(next|coming|this)\s+(week|seven days|7 days)\b|\b(seven|7)[- ]day\b|\bweek(ly)?\b|week ahead")
RANK_RE = re.compile(r"\b(top|highest|riskiest|worst|most)\b.*\b(zips?|areas?|neighbou?rhoods?|places|locations)\b|\brank\b")
MODEL_RE = re.compile(r"reliab|accura|model quality|calibrat|how good|trust")


def plan_request(question: str, ctx: dict) -> dict:
    """ctx: categories, area, category, forecast_day (date), now (Timestamp), start, end (Timestamps)."""
    q = question.lower()
    codes = list(dict.fromkeys(re.findall(r"(?<![0-9])[0-9]{5}(?![0-9])", question)))
    if codes:
        area = codes[0]
    elif re.search(r"\b(dallas|county|all areas|citywide|all zips?)\b", q) or RANK_RE.search(q):
        area = "All Dallas County"
    else:
        area = ctx["area"]

    categories = ctx["categories"]
    category = ctx["category"]
    if re.search(r"\b(any|all|overall|total)\b.{0,12}\b(crime|events|incidents)\b", q) and ANY in categories:
        category = ANY
    else:
        hit = next((c for c in sorted(categories, key=len, reverse=True) if c.lower() in q), None)
        if hit is None:
            hit = next((v for k, v in SYNONYMS.items() if k in q and v in categories), None)
        category = hit or category

    now, start, end = pd.Timestamp(ctx["now"]), pd.Timestamp(ctx["start"]), pd.Timestamp(ctx["end"])
    date = pd.Timestamp(ctx["forecast_day"])
    if "day after tomorrow" in q:
        date = now + pd.Timedelta(days=2)
    elif "tomorrow" in q:
        date = now + pd.Timedelta(days=1)
    elif "today" in q:
        date = now
    else:
        for i, name in enumerate(WEEKDAYS):
            if re.search(rf"\b{name}\b", q):
                match = [d for d in pd.date_range(start, end) if d.dayofweek == i]
                if match:
                    date = match[0]
                break
    explicit = re.search(r"\b\d{4}-\d{2}-\d{2}\b", q)
    if explicit:
        date = pd.Timestamp(explicit.group())

    horizon = "week" if WEEK_RE.search(q) else "day"
    top = 0
    if RANK_RE.search(q):
        n = re.search(r"\b(?:top|highest|riskiest|worst)\s*(\d{1,2})\b", q)
        top = min(25, max(3, int(n.group(1)))) if n else 10
    compare = codes[:MAX_COMPARE] if len(codes) >= 2 else []

    if MODEL_RE.search(q):
        panel = "Model quality"
    else:
        panel = "AI analyst"
    if re.search(r"per capita|per 1,?000|\brate\b", q):
        layer = LAYERS[3]
    elif "histor" in q and not re.search(r"forecast|predict|future|next", q):
        layer = LAYERS[2]
    elif horizon == "week":
        layer = LAYERS[1]
    else:
        layer = LAYERS[0]
    return dict(area=area, category=category, date=str(date.date()), panel=panel, layer=layer,
                compare=compare, horizon=horizon, top=top)


def validate_plan(plan: dict, all_zips: list, categories: list, start, end):
    """Return (clean_plan, note). Raises ValueError for unsupported requests."""
    plan = dict(plan)
    area, compare = plan["area"], list(plan.get("compare") or [])
    if area not in list(all_zips) + ["All Dallas County"] or any(z not in all_zips for z in compare):
        raise ValueError("That ZIP is outside the mapped Dallas County area.")
    if plan["category"] not in categories or plan["panel"] not in PANELS or plan["layer"] not in LAYERS:
        raise ValueError("Unsupported analytical request.")
    plan["horizon"] = plan.get("horizon") if plan.get("horizon") in ("day", "week") else "day"
    plan["top"] = int(plan.get("top") or 0)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    date, note = pd.Timestamp(plan["date"]).normalize(), ""
    if not start <= date <= end:
        note = (f"{date.date()} is outside the forecast window ({start.date()} to {end.date()}), "
                f"so I used {max(start, min(date, end)).date()}.")
        date = max(start, min(date, end))
    plan["date"] = str(date.date())
    return plan, note


LLM_SCHEMA = {
    "type": "object",
    "properties": {"area": {"type": "string"}, "category": {"type": "string"}, "date": {"type": "string"},
                   "panel": {"type": "string"}, "layer": {"type": "string"},
                   "compare": {"type": "array", "items": {"type": "string"}},
                   "horizon": {"type": "string", "enum": ["day", "week"]}, "top": {"type": "integer"}},
    "required": ["area", "category", "date", "panel", "layer", "compare", "horizon", "top"],
    "additionalProperties": False,
}


def llm_plan(question: str, fallback: dict, ctx: dict, api_key: str, model: str = "gpt-4.1-mini") -> dict:
    """Optional LLM refinement of tool arguments. Raises on any failure (caller falls back)."""
    import requests
    system = (f"Choose analytical tool arguments only. Today is {pd.Timestamp(ctx['now']).date()}. "
              f"Current plan {fallback}. Categories {ctx['categories']}. Area must be a ZIP or 'All Dallas County'. "
              f"Panel one of {PANELS}. Layer one of {LAYERS}. Date ISO. horizon 'day' or 'week'. "
              "top = number of ZIPs to rank, 0 if not a ranking question. Never invent predictions.")
    r = requests.post(
        "https://api.openai.com/v1/chat/completions", headers={"Authorization": "Bearer " + api_key}, timeout=35,
        json={"model": model, "messages": [{"role": "system", "content": system},
                                           {"role": "user", "content": question[:300]}],
              "tools": [{"type": "function", "function": {"name": "analyze_area", "description": "Run geographic and statistical analysis",
                                                          "parameters": LLM_SCHEMA, "strict": True}}],
              "tool_choice": {"type": "function", "function": {"name": "analyze_area"}}})
    r.raise_for_status()
    args = json.loads(r.json()["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
    return {**fallback, **args}


# ====================================================================================================
# Insights
# ====================================================================================================

def month_is_partial(last_month: str, mature_through) -> bool:
    """True when history for ``last_month`` stops before the month ends."""
    end = pd.Period(last_month, "M").end_time.normalize()
    return pd.Timestamp(mature_through).normalize() < end


def ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def pct(x: float) -> str:
    x = 100 * float(x)
    return ">99.9%" if x > 99.9 else f"{x:.1f}%"


def rank_of(values: pd.Series, key: str):
    """(rank, n) of ``key`` within ``values`` (1 = highest); None if missing."""
    v = values.dropna()
    if key not in v.index:
        return None
    return int(v.rank(ascending=False, method="min")[key]), len(v)


def trend_sentence(series: pd.Series, partial: bool):
    """Compare the last complete month with the mean of the three before it."""
    complete = series.iloc[:-1] if partial and len(series) else series
    if len(complete) < 4:
        return None
    last, prior = complete.iloc[-1], complete.iloc[-4:-1].mean()
    if prior <= 0:
        return None
    change = 100 * (last / prior - 1)
    direction = "above" if change >= 0 else "below"
    return (f"The last complete month ({complete.index[-1]}) had {int(last):,} reports, "
            f"{abs(change):.0f}% {direction} the prior three-month average ({prior:,.0f}).")


def build_brief(*, area, category, period, series, partial, week_cat, p7_cat, p7_all, hist_by_zip, top_categories,
                city_share=None) -> list[str]:
    """Bullet statements about one ZIP. All numbers are computed upstream."""
    out = [f"**{int(series.sum()):,}** reported {category.lower()} events in {area} from {period[0]} to {period[1]}."]
    t = trend_sentence(series, partial)
    if t:
        out.append(t)
    if partial:
        out.append(f"The most recent month ({series.index[-1]}) is partial and excluded from that comparison.")
    r_hist = rank_of(hist_by_zip, area)
    r_fc = rank_of(p7_all, area)
    bits = []
    if r_fc:
        bits.append(f"{ordinal(r_fc[0])} of {r_fc[1]} covered ZIPs for 7-day forecast probability")
    if r_hist:
        bits.append(f"{ordinal(r_hist[0])} of {r_hist[1]} for historical volume")
    if bits:
        out.append("Ranks " + " and ".join(bits) + ".")
    if len(week_cat):
        hi, lo = week_cat.loc[week_cat.probability.idxmax()], week_cat.loc[week_cat.probability.idxmin()]
        out.append(f"Chance of at least one {category.lower()} report: {pct(hi.probability)} on {hi.date:%a %b %d} (highest) "
                   f"to {pct(lo.probability)} on {lo.date:%a %b %d} (lowest); about {pct(p7_cat)} across the week "
                   "(assumes independent days).")
        if week_cat.probability.min() > 0.97:
            out.append("Probabilities this close to 100% barely separate ZIPs; compare individual categories instead.")
    if len(top_categories):
        items = ", ".join(f"{r.crime} ({pct(r.probability)})" for r in top_categories.itertuples())
        out.append(f"Leading categories over the week: {items}.")
    if city_share is not None and city_share < 0.5:
        out.append(f"⚠ Only about {city_share:.0%} of this ZIP lies inside the City of Dallas, so Dallas PD data covers part of the area.")
    return out


def short_answer(*, area, category, horizon, date, daily_prob, p7, n_rank=None) -> str:
    if area == "All Dallas County":
        return f"Showing {category.lower()} across all ZIPs. Highest-ranked ZIPs are in the table below the map."
    if horizon == "week":
        text = f"{area} · {category}: about {pct(p7)} chance of at least one report in the next seven days"
    else:
        text = f"{area} · {category}: {pct(daily_prob)} chance of at least one report on {pd.Timestamp(date):%a %b %d}"
    if n_rank:
        text += f" (ranked {ordinal(n_rank[0])} of {n_rank[1]} ZIPs)"
    return text + "."


# ====================================================================================================
# Data pipeline (download, clean, backtest, train, export)
# ====================================================================================================

ROOT = Path(__file__).resolve().parent
ASSETS = Path(os.getenv("CRIMEPULSE_ASSETS", ROOT / "assets"))
CACHE = ROOT / "cache"
REQUIRED_ASSETS = ["historical_summary.csv", "model_metrics.csv", "dallas_zip_codes.geojson", "dashboard_model.joblib"]
OPTIONAL_ASSETS = ["calibration.csv", "meta.json"]

SOURCE = "https://www.dallasopendata.com/resource/qv6i-rri7"
FIELDS = ("incidentnum,servyr,city,state,zip_code,incident_address,reporteddate,date1,offincident,"
          "nibrs_code,nibrs_crime,nibrs_type,nibrs_group,weaponused")
COUNTY_URL = "https://www2.census.gov/geo/tiger/GENZ2024/shp/cb_2024_us_county_500k.zip"
ZCTA_URL = "https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_us_zcta520_500k.zip"
PLACE_URL = "https://www2.census.gov/geo/tiger/GENZ2024/shp/cb_2024_48_place_500k.zip"
POPULATION_URL = "https://api.census.gov/data/2023/acs/acs5?get=B01003_001E&for=zip%20code%20tabulation%20area:*"
DALLAS_CITY_GEOID = "4819000"

START_DAY = "2024-01-01"
FIRST_TARGET_DAY = "2024-07-01"
MIN_ZIP_INCIDENTS = 50        # covered ZIPs need this many incidents in total
MIN_CATEGORY_EVENTS = 100     # covered categories need this many events in total
FOLD_DAYS, N_FOLDS, MIN_TRAIN_DAYS = 60, 3, 240


_progress = None


def set_progress(callback) -> None:
    """The UI registers a callback so build messages show up on screen."""
    global _progress
    _progress = callback


def say(message: str) -> None:
    print(message)
    if _progress:
        try:
            _progress(message)
        except Exception:
            pass


# --------------------------------------------------------------------------- HTTP
def http_session():
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    s = requests.Session()
    retry = Retry(total=5, backoff_factor=1.5, status_forcelist=(429, 500, 502, 503, 504), allowed_methods=("GET",))
    s.mount("https://", HTTPAdapter(max_retries=retry))
    token = os.getenv("SOCRATA_APP_TOKEN")
    if token:
        s.headers["X-App-Token"] = token
    return s


def download(url: str, path: Path, session=None, overwrite: bool = False, timeout: int = 180) -> Path:
    path = Path(path)
    if path.exists() and not overwrite:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    s = session or http_session()
    tmp = path.with_suffix(path.suffix + ".part")
    with s.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.replace(path)
    return path


# --------------------------------------------------------------------------- geography
def fetch_population(session) -> dict[str, float]:
    try:
        r = session.get(POPULATION_URL, timeout=60)
        r.raise_for_status()
        rows = r.json()
        return {row[1]: float(row[0]) for row in rows[1:] if row[0] not in (None, "") and float(row[0]) >= 0}
    except Exception as exc:  # population is optional
        say(f"WARNING: could not fetch ZCTA population ({exc}); per-capita layer will be unavailable.")
        return {}


def prepare_geography() -> None:
    """Dallas County ZCTAs + share of each ZCTA inside the City of Dallas + population."""
    import geopandas as gpd
    import pyogrio

    s = http_session()
    county_zip = download(COUNTY_URL, CACHE / "county_source.zip", s)
    zcta_zip = download(ZCTA_URL, CACHE / "zcta_source.zip", s)
    place_zip = download(PLACE_URL, CACHE / "tx_place_source.zip", s)

    counties = gpd.read_file(county_zip).to_crs(4326)
    county = counties[counties.GEOID.eq("48113")][["geometry"]]
    if county.empty:
        raise ValueError("Dallas County boundary not found")
    info = pyogrio.read_info(zcta_zip)
    bounds = tuple(county.to_crs(info["crs"]).total_bounds)
    z = gpd.read_file(zcta_zip, bbox=bounds).to_crs(4326)
    z = z.rename(columns={"ZCTA5CE20": "zip"})[["zip", "geometry"]]

    # Dallas PD only reports for the City of Dallas, so measure how much of each ZCTA that is.
    places = gpd.read_file(place_zip).to_crs(4326)
    city = places[places.GEOID.eq(DALLAS_CITY_GEOID)][["geometry"]]
    if city.empty:
        raise ValueError("City of Dallas boundary not found")
    area_crs = 5070
    zc = z.to_crs(area_crs)
    zc["geometry"] = zc.geometry.make_valid()
    city_geom = city.to_crs(area_crs).geometry.make_valid().union_all()
    z["city_share"] = (zc.geometry.intersection(city_geom).area / zc.geometry.area).clip(0, 1).round(3).to_numpy()

    z = gpd.clip(z, county, keep_geom_type=True)
    z = z[~z.geometry.is_empty].copy()
    if z.empty:
        raise ValueError("No Dallas ZIP geometries found")
    pts = z.geometry.representative_point()
    z["latitude"], z["longitude"] = pts.y.round(5), pts.x.round(5)
    z["geometry"] = z.geometry.simplify(0.0003, preserve_topology=True)   # ~30 m: much smaller payload
    z["population"] = z["zip"].map(fetch_population(s))
    ASSETS.mkdir(parents=True, exist_ok=True)
    z.to_file(ASSETS / "dallas_zip_codes.geojson", driver="GeoJSON", COORDINATE_PRECISION=5)
    say(f"Exported {len(z)} Dallas County ZCTA regions "
          f"({int((z.city_share < 0.5).sum())} have <50% of their area inside the City of Dallas).")


# --------------------------------------------------------------------------- incidents
def fetch_incidents(refresh: bool = False) -> pd.DataFrame:
    file = CACHE / "dallas_2024_2026.csv.gz"
    if refresh or not file.exists():
        from urllib.parse import urlencode
        s = http_session()

        def read(url: str) -> pd.DataFrame:
            r = s.get(url, timeout=180)
            r.raise_for_status()
            return pd.read_csv(io.StringIO(r.text), dtype="string")

        where = "servyr >= 2024"
        expected = int(read(SOURCE + ".csv?" + urlencode({"$select": "count(*) AS n", "$where": where})).iloc[0, 0])
        pages = []
        for offset in range(0, expected, 25000):
            q = urlencode({"$select": ":id as source_row," + FIELDS, "$where": where,
                           "$limit": 25000, "$offset": offset, "$order": ":id"})
            pages.append(read(SOURCE + ".csv?" + q))
        data = pd.concat(pages, ignore_index=True)
        if len(data) != expected or data["source_row"].nunique() != expected:
            raise ValueError("The source changed during download; re-run the pipeline.")
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = file.with_suffix(".part")
        data.to_csv(tmp, compression="gzip", index=False)
        tmp.replace(file)
    return pd.read_csv(file, dtype="string")


def classify(d: pd.DataFrame) -> pd.Series:
    """Map NIBRS codes / offense text to dashboard categories (NA = outside the definition)."""
    code = d["nibrs_code"].fillna("")
    offense = d["offincident"].fillna("")
    group = d["nibrs_group"].fillna("")
    pub_int = d["nibrs_crime"].fillna("").eq("PUBLIC INTOXICATION")
    eligible = (group.eq("A") & ~code.isin(["", "09C", "999"])) | (
        group.eq("B") & (~code.isin(["", "90Z", "999"]) | pub_int))
    discharge = offense.str.contains(r"DISCHARG(?:E|ING).*?(?:FIREARM|GUN)|(?:DRIVE[- ]BY|NON[- ]?FATAL) SHOOTING", regex=True)
    discharge &= ~offense.str.contains(r"DISCHARGE/DISPLAY|ATTEMPT|INVESTIGATION", regex=True)
    conditions = [
        code.eq("09A"), discharge, code.eq("240"), code.isin(["23F", "23G"]), code.eq("23C"), code.str.startswith("23"),
        code.eq("220"), code.eq("120"), code.str.startswith("13"), code.eq("290"), code.str.startswith("35"),
        code.str.startswith("26") | code.isin(["250", "270"]), code.eq("520"), code.eq("90J"), code.eq("90D"),
        pub_int, code.eq("90C"), code.eq("200")]
    labels = ["Murder / nonnegligent manslaughter", "Shooting / firearm discharge", "Motor vehicle theft",
              "Theft from a vehicle / vehicle parts", "Shoplifting", "Other theft", "Burglary", "Robbery",
              "Assault / intimidation", "Vandalism", "Drug offense", "Fraud / forgery", "Other weapon offense",
              "Trespassing", "Driving under the influence", "Public intoxication", "Disorderly conduct", "Arson"]
    crime = pd.Series(np.select([c.fillna(False).to_numpy(dtype=bool) for c in conditions], labels,
                                default="Other coded offense"), index=d.index, dtype="object")
    crime[~eligible.fillna(False).to_numpy(dtype=bool)] = pd.NA
    return crime


def clean_incidents(raw: pd.DataFrame, today: pd.Timestamp | None = None):
    """Raw Socrata rows -> (one row per incident x category, metadata)."""
    d = raw.copy()
    for col in ["city", "state", "offincident", "nibrs_code", "nibrs_group", "nibrs_crime", "incident_address"]:
        d[col] = d[col].str.strip().str.upper().str.replace(r"\s+", " ", regex=True)
    d = d.loc[d["city"].eq("DALLAS").fillna(False)].copy()
    d["zip"] = d["zip_code"].str.extract(r"^(\d{5})(?:-\d{4}|\.0+)?$", expand=False).replace("00000", pd.NA)
    d["day"] = pd.to_datetime(d["date1"].str[:10], errors="coerce")
    d["report_day"] = pd.to_datetime(d["reporteddate"].str[:10], errors="coerce")
    if today is None:
        today = pd.Timestamp.now(tz="America/Chicago").normalize().tz_localize(None)
    latest_report = d.loc[d["report_day"].le(today), "report_day"].max()
    data_through = min(today - pd.Timedelta(days=1), latest_report - pd.Timedelta(days=1))
    mature_through = data_through - pd.Timedelta(days=MATURITY)
    d["crime"] = classify(d)

    usable = d.dropna(subset=["crime", "incidentnum", "zip", "day", "report_day"]).copy()
    usable = usable[usable["report_day"].le(data_through) & usable["day"].ge(START_DAY)].copy()
    usable["delay"] = (usable["report_day"] - usable["day"]).dt.days
    n_before = len(usable)
    n_late = int(usable["delay"].gt(MATURITY).sum())
    n_negative = int(usable["delay"].lt(0).sum())
    usable = usable[usable["delay"].between(0, MATURITY)].copy()
    keys = usable.groupby("incidentnum")[["day", "zip"]].nunique()
    conflicts = keys.index[(keys > 1).any(axis=1)]
    usable = usable.loc[~usable["incidentnum"].isin(conflicts)]
    events = usable.sort_values("report_day").drop_duplicates(["incidentnum", "crime"]).copy()
    meta = {"data_through": data_through, "mature_through": mature_through,
            "late_excluded_share": round(n_late / max(1, n_before), 4), "negative_delay_rows": n_negative,
            "conflicting_incident_ids": int(len(conflicts)), "source_rows": int(len(raw)), "dallas_rows": int(len(d))}
    return events, meta


# --------------------------------------------------------------------------- features
def make_folds(n_days: int, fold_len: int = FOLD_DAYS, n_folds: int = N_FOLDS, gap: int = LAG_MAX,
               min_train: int = MIN_TRAIN_DAYS):
    """Expanding-window rolling-origin folds: (train_end, test_start, test_end) in day indices."""
    folds = []
    for k in range(n_folds):
        te = n_days - k * fold_len
        ts = te - fold_len
        tr = ts - gap
        if tr < min_train:
            break
        folds.append((tr, ts, te))
    return folds[::-1]


def build_history(events: pd.DataFrame, zips: list, crimes: list, mature_through: pd.Timestamp):
    categories = crimes + [ANY]
    any_event = events.drop_duplicates("incidentnum").assign(crime=ANY)
    history_events = pd.concat([events, any_event], ignore_index=True)
    pairs = pd.MultiIndex.from_product([zips, categories], names=["zip", "crime"])
    days = pd.date_range(START_DAY, mature_through, freq="D")
    counts = (history_events.groupby(["day", "zip", "crime"]).size().unstack(["zip", "crime"], fill_value=0)
              .reindex(index=days, columns=pairs, fill_value=0))
    daily = (counts > 0).astype("float32")
    history = {f"p{w}": daily.rolling(w, min_periods=1).mean().to_numpy(dtype="float32") for w in (28, 84, 365)}
    history["count84"] = counts.rolling(84, min_periods=1).mean().to_numpy(dtype="float32")
    weekday_history = {}
    for w in range(7):
        same = daily[daily.index.dayofweek == w].rolling(26, min_periods=1).mean()
        weekday_history[w] = same.reindex(days, method="ffill").to_numpy(dtype="float32")
    return days, pairs, daily, history, weekday_history


def training_frame(days, pairs, daily, history, weekday_history):
    """One row per (target day, ZIP, category). Target day t uses features from t - lag,
    where lag cycles through LAG_MIN..LAG_MAX so training matches what the app does."""
    target_days = days[days >= FIRST_TARGET_DAY]
    ords = np.array([d.toordinal() for d in target_days])
    lags = LAG_MIN + (ords % (LAG_MAX - LAG_MIN + 1))
    idx = days.get_indexer(target_days - pd.to_timedelta(lags, unit="D"))
    if (idx < 0).any():
        raise ValueError("Not enough history before the first target day.")
    pair_n = len(pairs)
    cats = pairs.get_level_values("crime")
    cat_codes = pd.Categorical(cats, categories=list(dict.fromkeys(cats))).codes
    parts = {k: v[idx].ravel() for k, v in history.items()}
    parts["same_weekday"] = np.stack([weekday_history[w][i] for w, i in zip(target_days.dayofweek, idx)]).ravel()
    parts["weekday"] = np.repeat(target_days.dayofweek, pair_n)
    parts["month"] = np.repeat(target_days.month, pair_n)
    parts["category"] = np.tile(cat_codes, len(target_days))
    X = pd.DataFrame(parts)
    X["same_weekday"] = X["same_weekday"].fillna(X["p365"])
    y = daily.loc[target_days].to_numpy().ravel().astype(np.int8)
    return target_days, X, y


# --------------------------------------------------------------------------- models
def fit_candidates(X: pd.DataFrame, y: np.ndarray, only: str | None = None) -> dict:
    from sklearn.decomposition import PCA
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    fitted = {"ZIP annual frequency": None, "Seasonal frequency blend": None}
    want = lambda n: only is None or only == n
    if want("PCA + logistic regression"):
        fitted["PCA + logistic regression"] = make_pipeline(
            StandardScaler(), PCA(n_components=0.95, svd_solver="full"), LogisticRegression(max_iter=500)
        ).fit(X[LINEAR_COLUMNS], y)
    if want("Logistic regression"):
        fitted["Logistic regression"] = LogisticRegression(max_iter=500).fit(X[LINEAR_COLUMNS], y)
    if want("Gradient boosting"):
        fitted["Gradient boosting"] = HistGradientBoostingClassifier(
            max_iter=150, max_leaf_nodes=15, min_samples_leaf=150, learning_rate=0.08, l2_regularization=3,
            categorical_features=["category"], early_stopping=False, random_state=42).fit(X, y)
    return fitted


def score(y: np.ndarray, p: np.ndarray) -> dict:
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"brier": brier_score_loss(y, p), "logloss": log_loss(y, p, labels=[0, 1]),
            "ap": average_precision_score(y, p) if y.any() else np.nan,
            "auc": roc_auc_score(y, p) if 0 < y.mean() < 1 else np.nan}


CAL_BINS = [0, .01, .02, .05, .1, .2, .3, .5, .7, .9, 1.0001]


def backtest(X, y, n_days, nz, ncat, folds):
    """Rolling-origin evaluation. Scores both per-category and the 'Any covered crime' output."""
    pair_n = nz * ncat
    rows, oof = [], {}
    for k, (tr, ts, te) in enumerate(folds):
        fitted = fit_candidates(X.iloc[: tr * pair_n], y[: tr * pair_n])
        Xte = X.iloc[ts * pair_n: te * pair_n]
        y3 = y[ts * pair_n: te * pair_n].reshape(-1, nz, ncat)
        for name in MODEL_NAMES:
            p3 = monotone_any(model_probabilities(name, fitted[name], Xte), nz, ncat).reshape(-1, nz, ncat)
            for scope, ys, ps in (("Category-level", y3[:, :, :-1], p3[:, :, :-1]), (ANY, y3[:, :, -1], p3[:, :, -1])):
                ys, ps = ys.ravel(), ps.ravel()
                rows.append({"fold": k, "Model": name, "Scope": scope, **score(ys, ps)})
                store = oof.setdefault((name, scope), ([], []))
                store[0].append(ys); store[1].append(ps)
    folds_df = pd.DataFrame(rows)
    base = folds_df[folds_df.Model.eq(MODEL_NAMES[0])].set_index(["fold", "Scope"])["brier"]
    folds_df["skill"] = 1 - folds_df["brier"].to_numpy() / base.reindex(
        pd.MultiIndex.from_frame(folds_df[["fold", "Scope"]])).to_numpy()
    metrics = (folds_df.groupby(["Model", "Scope"], sort=False)
               .agg(folds=("fold", "nunique"), brier=("brier", "mean"), logloss=("logloss", "mean"),
                    ap=("ap", "mean"), auc=("auc", "mean"), skill=("skill", "mean")).reset_index())
    metrics.columns = ["Model", "Scope", "Folds", "Brier loss", "Log loss", "Average precision", "ROC AUC",
                       "Brier skill vs ZIP annual"]
    return metrics, oof


def calibration_table(oof, name):
    out = []
    for scope in ("Category-level", ANY):
        ys, ps = (np.concatenate(v) for v in oof[(name, scope)])
        df = pd.DataFrame({"y": ys, "p": ps, "bin": pd.cut(ps, CAL_BINS, right=False)})
        g = df.groupby("bin", observed=True).agg(n=("y", "size"), mean_predicted=("p", "mean"), observed_rate=("y", "mean"))
        g = g.reset_index()
        g["Scope"] = scope
        g["bin"] = g["bin"].astype(str)
        out.append(g)
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------------- orchestration
def train_and_export(events: pd.DataFrame, meta: dict, out_dir: Path | None = None) -> dict:
    import joblib
    import sklearn

    out = Path(out_dir or ASSETS)
    out.mkdir(parents=True, exist_ok=True)
    data_through, mature_through = pd.Timestamp(meta["data_through"]), pd.Timestamp(meta["mature_through"])

    zip_counts = events.groupby("zip")["incidentnum"].nunique()
    zips = sorted(zip_counts[zip_counts >= MIN_ZIP_INCIDENTS].index)
    cat_counts = events.groupby("crime")["incidentnum"].nunique()
    crimes = sorted(cat_counts[cat_counts >= MIN_CATEGORY_EVENTS].index)
    events = events[events["zip"].isin(zips) & events["crime"].isin(crimes)].copy()
    say(f"Coverage: {len(zips)} ZIPs, {len(crimes)} categories, {len(events):,} incident-category records.")

    days, pairs, daily, history, weekday_history = build_history(events, zips, crimes, mature_through)
    target_days, X, y = training_frame(days, pairs, daily, history, weekday_history)
    nz, ncat = len(zips), len(crimes) + 1
    folds = make_folds(len(target_days))
    if not folds:
        raise ValueError("Not enough history for rolling-origin backtesting.")
    say(f"Backtesting {len(folds)} rolling-origin folds of {FOLD_DAYS} days each...")
    metrics, oof = backtest(X, y, len(target_days), nz, ncat, folds)
    cat = metrics[metrics.Scope.eq("Category-level")].sort_values(["Brier loss", "Log loss"])
    winner = cat.iloc[0]["Model"]
    say(f"Selected by mean Brier across folds: {winner}")

    estimator = fit_candidates(X, y, only=winner)[winner]       # final fit uses every mature target day
    last = len(days) - 1
    bundle = {
        "name": winner, "estimator": estimator, "input_columns": list(X.columns), "linear_columns": LINEAR_COLUMNS,
        "zips": zips, "crimes": crimes, "data_through": data_through, "mature_through": mature_through,
        "window_start": data_through + pd.Timedelta(days=1), "window_end": data_through + pd.Timedelta(days=HORIZON),
        "history": {k: v[last] for k, v in history.items()},
        "weekday_history": {k: v[last] for k, v in weekday_history.items()},
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "late_excluded_share": meta.get("late_excluded_share"), "sklearn_version": sklearn.__version__,
    }
    assert pd.Timestamp(days[last]) == mature_through
    joblib.dump(bundle, out / "dashboard_model.joblib", compress=3)

    # No addresses or incident identifiers are exported.
    e = events[events.day.le(mature_through)]
    month = e["day"].dt.to_period("M").astype(str)
    monthly = e.groupby([month, "zip", "crime"]).incidentnum.nunique().rename("count").reset_index().rename(columns={"day": "month"})
    any_m = e.groupby([month, "zip"]).incidentnum.nunique().rename("count").reset_index().rename(columns={"day": "month"})
    any_m["crime"] = ANY
    pd.concat([monthly, any_m], ignore_index=True).to_csv(out / "historical_summary.csv", index=False)
    metrics.to_csv(out / "model_metrics.csv", index=False)
    calibration_table(oof, winner).to_csv(out / "calibration.csv", index=False)
    info = {k: (v.isoformat() if isinstance(v, pd.Timestamp) else v) for k, v in meta.items()}
    info.update(model=winner, n_zips=nz, n_categories=len(crimes), generated_at=bundle["generated_at"],
                window_start=str(bundle["window_start"].date()), window_end=str(bundle["window_end"].date()))
    (out / "meta.json").write_text(json.dumps(info, indent=2))
    say(f"Exported model assets to {out}")
    return bundle


def build_model_assets(refresh: bool = False) -> dict:
    raw = fetch_incidents(refresh)
    say(f"Source rows: {len(raw):,}")
    events, meta = clean_incidents(raw)
    say(f"Reports through {meta['data_through'].date()}; mature history through {meta['mature_through'].date()}; "
          f"{meta['late_excluded_share']:.1%} of incidents excluded for reporting delay > {MATURITY} days.")
    return train_and_export(events, meta)


def cli_main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", nargs="?", default="all", choices=["all", "geography", "model"])
    ap.add_argument("--refresh", action="store_true", help="re-download the Dallas incident data")
    a = ap.parse_args(argv)
    if a.task in ("all", "geography") and (a.refresh or not (ASSETS / "dallas_zip_codes.geojson").exists()):
        prepare_geography()
    if a.task in ("all", "model"):
        build_model_assets(refresh=a.refresh)




def build_everything(refresh: bool = False) -> None:
    """Used by the web app: geography once, model every time."""
    if not (ASSETS / "dallas_zip_codes.geojson").exists():
        prepare_geography()
    build_model_assets(refresh=refresh)


def assets_stale(today: pd.Timestamp | None = None, max_data_age_days: int = 2, min_build_age_hours: float = 12) -> bool:
    """True when the saved data is old AND was not rebuilt recently (avoids rebuild loops if the source lags)."""
    f = ASSETS / "meta.json"
    if not f.exists():
        return False
    try:
        meta = json.loads(f.read_text())
        today = today or pd.Timestamp.now(tz="America/Chicago").normalize().tz_localize(None)
        data_age = (today - pd.Timestamp(meta["data_through"])).days
        built_hours = (pd.Timestamp.now(tz="UTC") - pd.Timestamp(meta["generated_at"])).total_seconds() / 3600
        return data_age > max_data_age_days and built_hours > min_build_age_hours
    except Exception:
        return False


# ====================================================================================================
# Streamlit UI
# ====================================================================================================

@st.cache_resource(show_spinner=False)
def build_lock() -> threading.Lock:
    return threading.Lock()

def setting(name: str, default=None):
    value = os.getenv(name)
    if value:
        return value
    try:
        return st.secrets.get(name, default)
    except Exception:
        return default


@st.cache_resource(ttl=3600, show_spinner=False)
def sync_remote_assets(base: str) -> float:
    """Optional: pull the freshest published assets (set ASSET_BASE_URL) at most hourly."""
    s = http_session()
    for f in REQUIRED_ASSETS:
        download(f"{base}/{f}", ASSETS / f, s, overwrite=True)
    for f in OPTIONAL_ASSETS:
        try:
            download(f"{base}/{f}", ASSETS / f, s, overwrite=True)
        except Exception:
            pass
    return time.time()


@st.cache_data(show_spinner=False)
def load_tables(_stamp: float):
    hist = pd.read_csv(ASSETS / "historical_summary.csv", dtype={"zip": str})
    metrics = pd.read_csv(ASSETS / "model_metrics.csv")
    cal = pd.read_csv(ASSETS / "calibration.csv") if (ASSETS / "calibration.csv").exists() else pd.DataFrame()
    geo = json.loads((ASSETS / "dallas_zip_codes.geojson").read_text())
    info = {}
    for f in geo["features"]:
        p = f["properties"]
        share, pop = p.get("city_share"), p.get("population")
        info[str(p["zip"])] = dict(lat=p["latitude"], lon=p["longitude"], share=1.0 if share is None else float(share),
                                   pop=float(pop) if pop else np.nan)
    return hist, metrics, cal, geo, info


@st.cache_resource(show_spinner=False)
def load_model(_stamp: float):
    import joblib
    return joblib.load(ASSETS / "dashboard_model.joblib")


@st.cache_data(show_spinner=False)
def forecast_week(_bundle, generated_at: str) -> pd.DataFrame:
    return predict_window(_bundle)


@st.cache_data(show_spinner=False)
def forecast_p7(_bundle, generated_at: str) -> pd.DataFrame:
    return window_probability(forecast_week(_bundle, generated_at))


def on_map_select():
    """Click a ZIP dot to select it; box/lasso several to compare (max 6)."""
    sel = st.session_state.get("zip_map")
    try:
        points = sel["selection"]["points"]
    except Exception:
        points = []
    picked = []
    for p in points:
        cd = p.get("customdata")
        if isinstance(cd, (list, tuple)) and cd:
            cd = cd[0]
        z = str(cd or p.get("location") or p.get("text") or "")
        if z in st.session_state.get("_all_zips", []) and z not in picked:
            picked.append(z)
    if picked:
        st.session_state.area = picked[0]
        st.session_state.comparison = picked[: MAX_COMPARE] if len(picked) > 1 else []


def main() -> None:
    """Streamlit UI."""
    st.set_page_config(page_title="CrimePulse AI", page_icon="🌐", layout="wide")

    _missing = [m for m in ("joblib", "pandas", "plotly", "sklearn", "numpy", "requests")
                if importlib.util.find_spec(m) is None]
    if _missing:
        st.error("Missing Python dependencies: " + ", ".join(_missing))
        req = ROOT / "requirements.txt"
        st.info("Commit requirements.txt beside app.py in your repository, then reboot the app.")
        if req.exists():
            st.code(req.read_text(), language="text")
        st.stop()

    import plotly.express as px
    import plotly.graph_objects as go
    import sklearn


    st.markdown(
        """<style>
    .stApp{background:#09090b;color:#fafafa}
    .block-container{max-width:100%;padding:1rem 1.2rem}
    [data-testid="stHeader"]{background:#09090b}
    [data-testid="stMetric"]{background:#232329;padding:12px;border-radius:8px}
    [data-testid="stVerticalBlockBorderWrapper"]{border-color:#303036}
    .stButton button{border-color:#facc15}
    .stButton button[kind="primary"]{background:#facc15;color:#111}
    </style>""", unsafe_allow_html=True)
    st.markdown("### 🟡 CrimePulse AI  /  Dallas  /  Intelligence")


    # ------------------------------------------------------------------ assets
    base_url = setting("ASSET_BASE_URL")
    if base_url:
        try:
            sync_remote_assets(base_url.rstrip("/"))
        except Exception as exc:
            st.warning(f"Could not refresh assets from ASSET_BASE_URL ({exc}); using local copies if present.")

    allow_build = setting("CRIMEPULSE_ALLOW_BUILD", "1") != "0"
    lock = build_lock()


    def assets_missing():
        return [f for f in REQUIRED_ASSETS if not (ASSETS / f).exists()]


    def run_build(title: str, refresh: bool, needed) -> None:
        """Build under a shared lock so simultaneous visitors don't each start a multi-minute job."""
        with lock:
            if not needed():
                return
            with st.status(title, expanded=True) as status:
                set_progress(status.write)
                try:
                    build_everything(refresh)
                    status.update(label="Finished", state="complete", expanded=False)
                except Exception:
                    status.update(label="Failed", state="error")
                    raise
                finally:
                    set_progress(None)


    if assets_missing():
        if not allow_build:
            st.warning("Model assets are not built yet: " + ", ".join(assets_missing()))
            st.code("python app.py all --refresh", language="bash")
            st.stop()
        st.info("First-run setup: downloading Dallas Police and Census data and training the models. "
                "This takes several minutes; the page will load when it finishes.")
        try:
            run_build("Preparing data and models…", False, lambda: bool(assets_missing()))
        except Exception as exc:
            st.error(f"Setup failed: {exc}")
            st.caption("If this is a memory limit on a small host, build locally with `python app.py all --refresh` "
                       "and commit the generated ./assets folder.")
            st.stop()
        st.rerun()
    elif allow_build and not st.session_state.get("auto_refresh_tried") and assets_stale():
        st.session_state["auto_refresh_tried"] = True          # try once per session
        st.info("The saved forecast is out of date; refreshing it now (a few minutes).")
        try:
            run_build("Refreshing data and forecasts…", True, assets_stale)
            st.rerun()
        except Exception as exc:
            st.warning(f"Automatic refresh failed ({exc}); showing the previous forecast.")

    stamp = max((ASSETS / f).stat().st_mtime for f in REQUIRED_ASSETS)


    try:
        hist, metrics, calibration, geo, zip_info = load_tables(stamp)
        b = load_model(stamp)
    except Exception as exc:
        st.error(f"Cannot load dashboard assets: {exc}. Rebuild them with `python app.py all` using the pinned requirements.")
        st.stop()
    if "mature_through" not in b or "Scope" not in metrics.columns:
        st.error("These assets were built by an older version of CrimePulse. Rebuild them with `python app.py all --refresh`.")
        st.stop()
    if b["sklearn_version"] != sklearn.__version__:
        st.error(f"Assets were built with scikit-learn {b['sklearn_version']} but {sklearn.__version__} is installed. "
                 "Pin scikit-learn in requirements.txt to the build version, or rebuild the assets.")
        st.stop()


    week = forecast_week(b, b["generated_at"])
    p7 = forecast_p7(b, b["generated_at"])
    week_idx = week.set_index(["zip", "crime", "date"])["probability"]

    now = pd.Timestamp.now(tz="America/Chicago").normalize().tz_localize(None)
    start, end = pd.Timestamp(b["window_start"]), pd.Timestamp(b["window_end"])
    data_through, mature_through = pd.Timestamp(b["data_through"]), pd.Timestamp(b["mature_through"])
    ALL_ZIPS = sorted(zip_info)
    months = sorted(hist.month.unique())
    categories = [ANY] + list(b["crimes"])
    last_month_partial = month_is_partial(months[-1], mature_through)

    if now > end:
        st.error(f"The saved forecast window ended {end:%b %d}. New data has not been published since "
                 f"{data_through:%b %d}; use the refresh button under \"Data freshness & notes\".")
    elif (now - data_through).days > 3:
        st.warning(f"Data is {(now - data_through).days} days old (reports through {data_through:%b %d}).")

    with st.expander("Data freshness & notes"):
        st.write(f"Reports through **{data_through:%Y-%m-%d}** · history used for forecasts through **{mature_through:%Y-%m-%d}** "
                 f"· forecast window **{start:%b %d}–{end:%b %d, %Y}** · model **{b['name']}** · built {b['generated_at'][:16].replace('T', ' ')} UTC")
        late = b.get("late_excluded_share")
        late_txt = f" ({late:.1%} of records)" if late is not None else ""
        st.markdown(
            f"- Incidents reported more than {MATURITY} days after they occurred are excluded{late_txt}, which biases counts slightly low.\n"
            f"- The most recent {MATURITY} days are held out of history because reports are still arriving; "
            "forecasts use the newest *mature* history.\n"
            "- Probabilities are the chance of **at least one** report in a ZIP and category, not expected counts. "
            "The 7-day chance multiplies daily complements and assumes independent days.\n"
            "- Dallas PD only covers the City of Dallas. ZIPs mostly outside the city are greyed out by default.")
        if allow_build and st.button("Refresh data and forecasts now (takes a few minutes)"):
            try:
                run_build("Downloading and rebuilding…", True, lambda: True)
                st.rerun()
            except Exception as exc:
                st.error(f"Refresh failed: {exc}")

    # ------------------------------------------------------------------ state
    defaults = {"area": "All Dallas County", "layer": LAYERS[0], "panel": "Overview", "event_category": ANY,
                "forecast_day": max(start, min(now + pd.Timedelta(days=1), end)).date(),
                "conversation": [], "comparison": [], "ranking": 0, "llm_calls": 0, "include_partial": False}
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)
    st.session_state["_all_zips"] = ALL_ZIPS
    if not start.date() <= st.session_state.forecast_day <= end.date():
        st.session_state.forecast_day = start.date()
    if st.session_state.layer not in LAYERS:
        st.session_state.layer = LAYERS[0]


    def lookup_daily(z, cat, d):
        try:
            return float(week_idx[(z, cat, pd.Timestamp(d))])
        except KeyError:
            return np.nan


    def lookup_p7(z, cat):
        m = p7[(p7.zip == z) & (p7.crime == cat)]
        return float(m.probability.iloc[0]) if len(m) else np.nan


    # ------------------------------------------------------------------ AI request box
    st.markdown("#### Ask CrimePulse AI")
    with st.form("agent_query"):
        qcol, bcol = st.columns([5, 1])
        with qcol:
            question = st.text_input("Ask CrimePulse", label_visibility="collapsed", max_chars=300,
                                     placeholder="75201 next 7 days · compare 75201 75204 · top 10 zips for vehicle theft · model reliability")
        with bcol:
            submitted = st.form_submit_button("Analyze", type="primary")
    if submitted and question.strip():
        try:
            ctx = dict(categories=categories, area=st.session_state.area, category=st.session_state.event_category,
                       forecast_day=st.session_state.forecast_day, now=now, start=start, end=end)
            plan = plan_request(question, ctx)
            key = setting("OPENAI_API_KEY")
            if key and st.session_state.llm_calls < 20:
                try:
                    st.session_state.llm_calls += 1
                    plan = llm_plan(question, plan, ctx, key, setting("OPENAI_MODEL", "gpt-4.1-mini"))
                except Exception:
                    st.warning("Optional AI planner unavailable; using the local planner.")
            plan, note = validate_plan(plan, ALL_ZIPS, categories, start, end)
            st.session_state.update(area=plan["area"], event_category=plan["category"], panel=plan["panel"],
                                    layer=plan["layer"], comparison=plan["compare"], ranking=plan["top"],
                                    forecast_day=pd.Timestamp(plan["date"]).date())
            cat_p7 = p7[p7.crime.eq(plan["category"])].set_index("zip").probability
            rank = rank_of(cat_p7, plan["area"])
            answer = short_answer(area=plan["area"], category=plan["category"], horizon=plan["horizon"],
                                           date=plan["date"], daily_prob=lookup_daily(plan["area"], plan["category"], plan["date"]),
                                           p7=lookup_p7(plan["area"], plan["category"]), n_rank=rank if plan["horizon"] == "week" else None)
            st.session_state.conversation.append((question, (note + " " if note else "") + answer))
        except Exception as exc:
            st.warning(str(exc))
    for q, a in st.session_state.conversation[-4:]:
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant"):
            st.write(a)


    # ------------------------------------------------------------------ map callbacks
    # ------------------------------------------------------------------ layout
    left, center, right = st.columns([1.15, 4.6, 1.65], gap="small")
    with left:
        with st.container(border=True):
            st.markdown("**Event filters**")
            selected = st.selectbox("Geographic area", ["All Dallas County"] + ALL_ZIPS, key="area")
            period = st.select_slider("Historical months", options=months, value=(months[0], months[-1]))
            st.caption("Data source: Dallas Police Department")
            category = st.selectbox("Event type", categories, key="event_category")
            mode = st.radio("Map layer", LAYERS, key="layer")
            day = st.date_input("Forecast date", min_value=start.date(), max_value=end.date(), key="forecast_day")
            basemap = st.radio("Basemap", ["Satellite", "Dark streets"])
            include_partial = st.checkbox("Include ZIPs mostly outside the City of Dallas", key="include_partial",
                                          help="Dallas PD data only covers the City of Dallas, so these ZIPs are undercounted.")
            st.caption("ZIP-level analysis only; no incident coordinates or radius estimates.")

    filtered = hist[hist.month.between(*period)]
    local = filtered if selected == "All Dallas County" else filtered[filtered.zip.eq(selected)]
    day_ts = pd.Timestamp(day)
    wk_cat = week[week.crime.eq(category)]
    hist_counts = filtered[filtered.crime.eq(category)].groupby("zip")["count"].sum().reindex(b["zips"], fill_value=0)
    population = pd.Series({z: i["pop"] for z, i in zip_info.items()})

    probability_layer = mode in (LAYERS[0], LAYERS[1])
    if mode == LAYERS[0]:
        values, label = wk_cat[wk_cat.date.eq(day_ts)].set_index("zip").probability * 100, "Daily probability (%)"
    elif mode == LAYERS[1]:
        values, label = p7[p7.crime.eq(category)].set_index("zip").probability * 100, "7-day chance (%)"
    elif mode == LAYERS[2]:
        values, label = hist_counts.astype(float), "Reported incidents"
    else:
        pop = population.reindex(hist_counts.index)
        values = (hist_counts / pop.where(pop > 0) * 1000)
        label = "Reports per 1,000 residents"
        if values.notna().sum() == 0:
            values, label = hist_counts.astype(float), "Reported incidents (population unavailable)"

    mapdf = pd.DataFrame({"zip": ALL_ZIPS})
    mapdf["value"] = mapdf.zip.map(values)
    mapdf["share"] = mapdf.zip.map(lambda z: zip_info[z]["share"])
    partial_cov = mapdf.share.lt(0.5) & (not include_partial)
    groups = {"partial": mapdf[partial_cov], "absent": mapdf[~partial_cov & mapdf.value.isna()],
              "valid": mapdf[~partial_cov & mapdf.value.notna()]}


    def color_range(v: pd.Series, probability: bool):
        a = v.dropna().to_numpy(float)
        if a.size == 0:
            return 0.0, 1.0
        lo, hi = np.percentile(a, [5, 95])
        if not probability:
            lo = 0.0
        if hi - lo < 1e-9:
            hi = lo + 1.0
        return float(max(lo, 0)), float(min(hi, 100) if probability else hi)


    zmin, zmax = color_range(groups["valid"].value, probability_layer)
    fig = go.Figure()
    grey = [[0, "#777780"], [1, "#777780"]]
    for kind, frame in (("absent", groups["absent"]), ("partial", groups["partial"])):
        if frame.empty:
            continue
        text = ["No model coverage" if kind == "absent" else f"Partial Dallas PD coverage ({s:.0%} of ZIP is inside the city)"
                for s in frame.share]
        fig.add_trace(go.Choroplethmap(geojson=geo, locations=frame.zip, z=[0] * len(frame), text=text,
                                       featureidkey="properties.zip", colorscale=grey, zmin=0, zmax=1, marker_opacity=0.3,
                                       marker_line_width=0.7, showscale=False, hovertemplate="ZIP %{location}<br>%{text}<extra></extra>",
                                       selected=dict(marker=dict(opacity=0.3)), unselected=dict(marker=dict(opacity=0.3))))
    valid = groups["valid"]
    if not valid.empty:
        fig.add_trace(go.Choroplethmap(
            geojson=geo, locations=valid.zip, z=valid.value, featureidkey="properties.zip", colorscale="Viridis",
            zmin=zmin, zmax=zmax, marker_opacity=0.68, marker_line_width=0.7,
            selected=dict(marker=dict(opacity=0.68)), unselected=dict(marker=dict(opacity=0.68)),   # don't dim on click
            colorbar=dict(title=dict(text=label, side="right"), orientation="v", x=1.0, xanchor="left", y=0.5, len=0.7,
                          thickness=12, tickfont=dict(color="white")),
            hovertemplate="ZIP %{location}<br>" + label + ": %{z:.2f}<extra></extra>"))
    fig.add_trace(go.Scattermap(  # small dots: click one ZIP, or box/lasso several to compare
        lat=[zip_info[z]["lat"] for z in ALL_ZIPS], lon=[zip_info[z]["lon"] for z in ALL_ZIPS], mode="markers",
        marker=dict(size=8, color="white", opacity=0.4), customdata=ALL_ZIPS, hoverinfo="none",
        selected=dict(marker=dict(color="#facc15", opacity=1, size=12)), unselected=dict(marker=dict(opacity=0.4))))
    lat, lon = 32.77, -96.78
    if selected in zip_info:
        lat, lon = zip_info[selected]["lat"], zip_info[selected]["lon"]
        fig.add_trace(go.Scattermap(lat=[lat], lon=[lon], mode="markers", marker=dict(size=16, color="#facc15"),
                                    text=[selected], hovertemplate="ZIP %{text} (selected)<extra></extra>"))
    map_style, map_layers = "carto-darkmatter", []
    if basemap == "Satellite":
        map_style = "white-bg"
        map_layers = [dict(below="traces", sourcetype="raster", sourceattribution="Esri World Imagery",
                           source=["https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"])]
    fig.update_layout(map=dict(style=map_style, layers=map_layers, center=dict(lat=lat, lon=lon),
                               zoom=9 if selected == "All Dallas County" else 11.5, uirevision=f"{selected}-{basemap}"),
                      height=730, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="#09090b", font_color="white",
                      showlegend=False, clickmode="event+select", dragmode="pan")

    with center:
        st.plotly_chart(fig, key="zip_map", on_select=on_map_select, selection_mode=("points", "box", "lasso"),
                        width="stretch", config={"displayModeBar": "hover", "displaylogo": False})
        scale_note = ("Colour scale spans the 5th–95th percentile of ZIPs so differences are visible; values beyond it are clipped (hover for exact values). "
                      if probability_layer else "Colour scale runs from zero to the 95th percentile of ZIPs. ")
        st.caption(scale_note + "Click a dot to select a ZIP; box/lasso several to compare. Grey = no model coverage or mostly outside the City of Dallas. "
                   "ZIP-area aggregates, not exact incident locations; Census ZCTAs approximate ZIP boundaries. Satellite imagery © Esri and contributors.")
        st.caption(f"Reports through {data_through:%Y-%m-%d} · Forecast {start:%b %d}–{end:%b %d, %Y}")

    # ------------------------------------------------------------------ chart helpers
    period_months = [m for m in months if period[0] <= m <= period[1]]
    series = local[local.crime.eq(category)].groupby("month")["count"].sum().reindex(period_months, fill_value=0)
    partial = bool(last_month_partial and len(series) and series.index[-1] == months[-1])
    covered = selected == "All Dallas County" or selected in b["zips"]
    share_sel = zip_info[selected]["share"] if selected in zip_info else None
    localpred = week[week.zip.eq(selected) & week.date.eq(day_ts)]


    def show_chart(f, key, height=300):
        f.update_layout(template="plotly_dark", paper_bgcolor="#16161c", plot_bgcolor="#16161c", height=height,
                        margin=dict(l=5, r=5, t=20, b=5))
        st.plotly_chart(f, key=key, width="stretch")


    def trend_figure(s: pd.Series, is_partial: bool) -> go.Figure:
        f = go.Figure()
        full = s.iloc[:-1] if is_partial else s
        f.add_trace(go.Scatter(x=list(full.index), y=list(full.values), mode="lines+markers", name="Complete months",
                               line=dict(color="#facc15")))
        if is_partial and len(s):
            xs = list(full.index[-1:]) + [s.index[-1]]
            ys = list(full.values[-1:]) + [s.iloc[-1]]
            f.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", name=f"{s.index[-1]} (partial)",
                                   line=dict(color="#9ca3af", dash="dash"), marker=dict(symbol="circle-open", size=10)))
        f.update_layout(showlegend=is_partial, yaxis_title="Reports", legend=dict(orientation="h", y=1.15))
        return f


    def breakdown_figure(frame: pd.DataFrame, n: int = 12) -> go.Figure:
        counts = frame[frame.crime.ne(ANY)].groupby("crime", as_index=False)["count"].sum().nlargest(n, "count").sort_values("count")
        return px.bar(counts, x="count", y="crime", orientation="h")


    def forecast_line(z: str) -> go.Figure:
        d = week[week.zip.eq(z) & week.crime.eq(category)].assign(percent=lambda x: 100 * x.probability)
        top = float(d.percent.max()) if len(d) else 100
        return px.line(d, x="date", y="percent", markers=True, range_y=[0, min(100, max(10, top * 1.2))])


    def rank_table(n: int) -> pd.DataFrame:
        t = p7[p7.crime.eq(category)].set_index("zip")[["probability"]].rename(columns={"probability": "7-day chance"})
        t["7-day chance"] *= 100
        t["Reports (period)"] = hist_counts.reindex(t.index).astype(int)
        t["% in city"] = [round(100 * zip_info[z]["share"]) for z in t.index]
        if not include_partial:
            t = t[t["% in city"] >= 50]
        return t.sort_values("7-day chance", ascending=False).head(n).round(1).reset_index().rename(columns={"zip": "ZIP"})


    # ------------------------------------------------------------------ right-hand panel
    with right:
        with st.container(border=True):
            tab = st.radio("Intelligence panel", ["Overview", "Trend analysis", "Breakdown", "Forecast", "AI analyst", "Model quality"],
                           horizontal=True, label_visibility="collapsed", key="panel")
            st.markdown(f"**{tab} · {selected}**")
            if not covered:
                st.info("No supported model history for this ZIP.")
            elif tab == "Overview":
                st.metric("Reported events", f"{int(series.sum()):,}")
                complete = series.iloc[:-1] if partial else series
                if len(complete) > 1 and complete.iloc[-2] > 0:
                    st.metric(f"Last complete month ({complete.index[-1]})", f"{int(complete.iloc[-1]):,}",
                              f"{(complete.iloc[-1] / complete.iloc[-2] - 1) * 100:+.1f}% vs prior month")
                if partial:
                    st.caption(f"{series.index[-1]} is partial (history through {mature_through:%b %d}) and is excluded from the month-over-month change.")
                if share_sel is not None and share_sel < 0.5:
                    st.warning(f"Only ~{share_sel:.0%} of this ZIP is inside the City of Dallas; counts cover that part only.")
                st.metric("Forecast horizon", "7 days")
                st.write("Selected model: " + b["name"])
            elif tab == "Trend analysis":
                show_chart(trend_figure(series, partial), "trend_panel")
            elif tab == "Breakdown":
                show_chart(breakdown_figure(local), "breakdown_panel")
            elif tab == "Forecast":
                if selected == "All Dallas County":
                    st.info("Select a ZIP for daily probabilities; county probabilities are not inferred from ZIP probabilities.")
                    st.markdown(f"**Highest 7-day chance · {category}**")
                    st.dataframe(rank_table(10), hide_index=True, width="stretch")
                else:
                    st.metric(f"{category} · {day_ts:%a %b %d}", pct(lookup_daily(selected, category, day_ts)))
                    st.metric("Next 7 days (approx.)", pct(lookup_p7(selected, category)))
                    show_chart(forecast_line(selected), "forecast_line_panel")
                    cats = localpred[localpred.crime.ne(ANY)].assign(percent=lambda x: 100 * x.probability).nlargest(10, "percent").sort_values("percent")
                    show_chart(px.bar(cats, x="percent", y="crime", orientation="h"), "forecast_bar_panel")
            elif tab == "AI analyst":
                st.caption("Deterministic analysis of computed statistics · an LLM, if configured, only helps parse your question")
                if selected == "All Dallas County":
                    st.info("Enter or click a ZIP to generate a location intelligence report.")
                else:
                    zp = p7[p7.zip.eq(selected) & p7.crime.ne(ANY)].nlargest(3, "probability")
                    for line in build_brief(
                            area=selected, category=category, period=period, series=series, partial=partial,
                            week_cat=week[week.zip.eq(selected) & week.crime.eq(category)].sort_values("date"),
                            p7_cat=lookup_p7(selected, category), p7_all=p7[p7.crime.eq(category)].set_index("zip").probability,
                            hist_by_zip=hist_counts, top_categories=zp, city_share=share_sel):
                        st.markdown("- " + line)
                    st.caption(f"Saved forecast: {start:%b %d}–{end:%b %d, %Y}. Area-level estimates, not personal risk.")
            else:  # Model quality
                sel = metrics[metrics.Model.eq(b["name"])]
                st.caption("Rolling-origin backtest (mean over folds). Brier skill > 0 means better than the ZIP annual-frequency baseline.")
                st.dataframe(metrics, hide_index=True, width="stretch", column_config={
                    c: st.column_config.NumberColumn(format="%.4f") for c in metrics.columns if c not in ("Model", "Scope", "Folds")})
                any_row = sel[sel.Scope.eq(ANY)]
                if len(any_row) and float(any_row["Brier skill vs ZIP annual"].iloc[0]) <= 0:
                    st.warning("The 'Any covered crime' output does not beat the baseline in backtesting; prefer individual categories.")
                if len(calibration):
                    cal = calibration.copy()
                    cf = px.line(cal, x="mean_predicted", y="observed_rate", color="Scope", markers=True,
                                 labels={"mean_predicted": "Predicted probability", "observed_rate": "Observed frequency"})
                    cf.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dot", color="#9ca3af"))
                    show_chart(cf, "calibration", 260)
                    st.caption("Points on the dotted diagonal mean predicted probabilities match what actually happened.")
            st.download_button("Export historical summary", local.to_csv(index=False), "crimepulse_summary.csv", "text/csv")
        st.caption("Reported crime reflects reporting and policing practices. Forecasts are not guarantees or individual risk assessments.")

    # ------------------------------------------------------------------ expanded report for a ZIP
    if selected != "All Dallas County":
        st.divider()
        st.subheader(f"Location intelligence report · ZIP {selected}")
        if not covered:
            st.warning("This ZIP is visible on the map but has no supported model coverage. No forecast is generated.")
        else:
            if share_sel is not None and share_sel < 0.5:
                st.warning(f"Only ~{share_sel:.0%} of this ZIP is inside the City of Dallas; Dallas PD data covers that part only.")
            st.caption(f"Dallas Police records · {period[0]} to {period[1]} · saved forecast {start:%b %d}–{end:%b %d, %Y}")
            r1, r2, r3 = st.columns(3)
            with r1:
                st.markdown("**Historical monthly trend**")
                show_chart(trend_figure(series, partial), "trend_report")
            with r2:
                st.markdown("**Historical category breakdown**")
                show_chart(breakdown_figure(local, 8), "breakdown_report")
            with r3:
                st.markdown("**Seven-day saved forecast**")
                show_chart(forecast_line(selected), "forecast_report")
            zip_week = week[week.zip.eq(selected) & week.crime.eq(category)].assign(percent=lambda x: 100 * x.probability)
            st.download_button("Download seven-day forecast", zip_week.to_csv(index=False), f"forecast_{selected}.csv", "text/csv")

    # ------------------------------------------------------------------ geographic explorer
    if selected == "All Dallas County" or st.session_state.comparison or st.session_state.ranking:
        st.subheader("Geographic forecast explorer")
        scope = st.session_state.comparison or [z for z in ALL_ZIPS if z in b["zips"] and (include_partial or zip_info[z]["share"] >= 0.5)]
        table = week[week.zip.isin(scope) & week.crime.eq(category)].copy()
        if table.empty:
            st.info("No supported forecasts for this selection.")
        else:
            n_top = st.session_state.ranking or 10
            if not st.session_state.comparison:
                st.markdown(f"**Top {n_top} ZIPs by 7-day chance · {category}**")
                st.dataframe(rank_table(n_top), hide_index=True, width="stretch")
            else:
                cmp_fig = px.line(table.assign(percent=100 * table.probability), x="date", y="percent", color="zip", markers=True,
                                  labels={"percent": "Daily probability (%)", "zip": "ZIP"})
                show_chart(cmp_fig, "compare_chart", 340)
            pivot = table.pivot(index="zip", columns="date", values="probability") * 100
            pivot.columns = [d.strftime("%a %b %d") for d in pivot.columns]
            st.caption("Daily probability (%) by ZIP. Missing areas have no model coverage. Saved window only.")
            st.dataframe(pivot.round(1), width="stretch")
            st.download_button("Export geographic forecasts", table.to_csv(index=False), "geographic_forecasts.csv", "text/csv")


# ====================================================================================================
# Entry point
# ====================================================================================================
from streamlit.runtime.scriptrunner import get_script_run_ctx  # noqa: E402

if get_script_run_ctx(suppress_warning=True) is not None:
    main()
elif __name__ == "__main__":
    cli_main()

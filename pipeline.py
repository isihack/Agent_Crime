"""CrimePulse data + training pipeline (runs offline / in CI, not in the web app).

    python pipeline.py all --refresh      # download, train, export to ./assets
    python pipeline.py geography          # only rebuild ZIP geometry
    python pipeline.py model              # only rebuild model + summaries

Outputs (./assets, override with CRIMEPULSE_ASSETS):
    dashboard_model.joblib  historical_summary.csv  model_metrics.csv
    calibration.csv         dallas_zip_codes.geojson  meta.json
"""
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from model import (ANY, HORIZON, LAG_MAX, LAG_MIN, LINEAR_COLUMNS, MATURITY, MODEL_NAMES,
                   model_probabilities, monotone_any)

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
        print(f"WARNING: could not fetch ZCTA population ({exc}); per-capita layer will be unavailable.")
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
    print(f"Exported {len(z)} Dallas County ZCTA regions "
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
    print(f"Coverage: {len(zips)} ZIPs, {len(crimes)} categories, {len(events):,} incident-category records.")

    days, pairs, daily, history, weekday_history = build_history(events, zips, crimes, mature_through)
    target_days, X, y = training_frame(days, pairs, daily, history, weekday_history)
    nz, ncat = len(zips), len(crimes) + 1
    folds = make_folds(len(target_days))
    if not folds:
        raise ValueError("Not enough history for rolling-origin backtesting.")
    print(f"Backtesting {len(folds)} rolling-origin folds of {FOLD_DAYS} days each...")
    metrics, oof = backtest(X, y, len(target_days), nz, ncat, folds)
    cat = metrics[metrics.Scope.eq("Category-level")].sort_values(["Brier loss", "Log loss"])
    winner = cat.iloc[0]["Model"]
    print(f"Selected by mean Brier across folds: {winner}")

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
    print("Exported model assets to", out)
    return bundle


def build_model_assets(refresh: bool = False) -> dict:
    raw = fetch_incidents(refresh)
    print(f"Source rows: {len(raw):,}")
    events, meta = clean_incidents(raw)
    print(f"Reports through {meta['data_through'].date()}; mature history through {meta['mature_through'].date()}; "
          f"{meta['late_excluded_share']:.1%} of incidents excluded for reporting delay > {MATURITY} days.")
    return train_and_export(events, meta)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", nargs="?", default="all", choices=["all", "geography", "model"])
    ap.add_argument("--refresh", action="store_true", help="re-download the Dallas incident data")
    a = ap.parse_args(argv)
    if a.task in ("all", "geography") and (a.refresh or not (ASSETS / "dallas_zip_codes.geojson").exists()):
        prepare_geography()
    if a.task in ("all", "model"):
        build_model_assets(refresh=a.refresh)


if __name__ == "__main__":
    main()

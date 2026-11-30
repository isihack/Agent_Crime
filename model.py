"""Prediction logic shared by the training pipeline and the dashboard.

Forecast design
---------------
Incident reports arrive with a delay, so the most recent MATURITY days of history
are incomplete. The model is therefore trained to forecast a target day using
features computed LAG_MIN..LAG_MAX days earlier, and the exported bundle stores the
latest *mature* history. Any day in the seven days after ``data_through`` can then be
forecast with a lag in that range, so the window rolls forward every time the
pipeline is re-run (no fixed Sunday origin).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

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

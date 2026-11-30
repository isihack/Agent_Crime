"""Plain-pandas helpers that turn computed tables into readable statements."""
from __future__ import annotations

import numpy as np
import pandas as pd

ANY = "Any covered crime"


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

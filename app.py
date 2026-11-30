"""CrimePulse AI - Dallas County dashboard (UI only; training lives in pipeline.py)."""
from __future__ import annotations

import importlib.util
import json
import os
import time
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="CrimePulse AI", page_icon="🌐", layout="wide")
ROOT = Path(__file__).resolve().parent

_missing = [m for m in ("joblib", "pandas", "plotly", "sklearn", "numpy", "requests")
            if importlib.util.find_spec(m) is None]
if _missing:
    st.error("Missing Python dependencies: " + ", ".join(_missing))
    req = ROOT / "requirements.txt"
    st.info("Commit requirements.txt beside app.py in your repository, then reboot the app.")
    if req.exists():
        st.code(req.read_text(), language="text")
    st.stop()

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sklearn

import insights
import model
import pipeline
import planner

ANY = model.ANY
LAYERS = planner.LAYERS
ASSETS = pipeline.ASSETS

st.markdown(
    """<style>
.block-container{max-width:100%;padding:1rem 1.2rem}
[data-testid="stMetric"]{background:#232329;padding:12px;border-radius:8px}
</style>""", unsafe_allow_html=True)
st.markdown("### 🟡 CrimePulse AI  /  Dallas  /  Intelligence")


def setting(name: str, default=None):
    value = os.getenv(name)
    if value:
        return value
    try:
        return st.secrets.get(name, default)
    except Exception:
        return default


# ------------------------------------------------------------------ assets
@st.cache_resource(ttl=3600, show_spinner=False)
def sync_remote_assets(base: str) -> float:
    """Optional: pull the freshest published assets (set ASSET_BASE_URL) at most hourly."""
    s = pipeline.http_session()
    for f in pipeline.REQUIRED_ASSETS:
        pipeline.download(f"{base}/{f}", ASSETS / f, s, overwrite=True)
    for f in pipeline.OPTIONAL_ASSETS:
        try:
            pipeline.download(f"{base}/{f}", ASSETS / f, s, overwrite=True)
        except Exception:
            pass
    return time.time()


base_url = setting("ASSET_BASE_URL")
if base_url:
    try:
        sync_remote_assets(base_url.rstrip("/"))
    except Exception as exc:
        st.warning(f"Could not refresh assets from ASSET_BASE_URL ({exc}); using local copies if present.")

missing = [f for f in pipeline.REQUIRED_ASSETS if not (ASSETS / f).exists()]
if missing:
    st.warning("Model assets are not built yet: " + ", ".join(missing))
    st.markdown("Assets are produced **outside** the web app so the server never has to train models. Run:")
    st.code("python pipeline.py all --refresh", language="bash")
    st.caption("The included GitHub Action does this daily and commits ./assets. "
               "Alternatively set ASSET_BASE_URL to a folder that hosts the asset files.")
    if setting("CRIMEPULSE_ALLOW_BUILD") == "1" and st.button("Build in this session (slow, memory-heavy)", type="primary"):
        try:
            with st.spinner("Downloading data and training models…"):
                pipeline.main(["all", "--refresh"])
            st.rerun()
        except Exception as exc:
            st.error(f"Build failed: {exc}")
    st.stop()

stamp = max((ASSETS / f).stat().st_mtime for f in pipeline.REQUIRED_ASSETS)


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
    return joblib.load(ASSETS / "dashboard_model.joblib")


try:
    hist, metrics, calibration, geo, zip_info = load_tables(stamp)
    b = load_model(stamp)
except Exception as exc:
    st.error(f"Cannot load dashboard assets: {exc}. Rebuild them with `python pipeline.py all` using the pinned requirements.")
    st.stop()
if "mature_through" not in b or "Scope" not in metrics.columns:
    st.error("These assets were built by an older version of CrimePulse. Rebuild them with `python pipeline.py all --refresh`.")
    st.stop()
if b["sklearn_version"] != sklearn.__version__:
    st.error(f"Assets were built with scikit-learn {b['sklearn_version']} but {sklearn.__version__} is installed. "
             "Pin scikit-learn in requirements.txt to the build version, or rebuild the assets.")
    st.stop()


@st.cache_data(show_spinner=False)
def forecast_week(_bundle, generated_at: str) -> pd.DataFrame:
    return model.predict_window(_bundle)


@st.cache_data(show_spinner=False)
def forecast_p7(_bundle, generated_at: str) -> pd.DataFrame:
    return model.window_probability(forecast_week(_bundle, generated_at))


week = forecast_week(b, b["generated_at"])
p7 = forecast_p7(b, b["generated_at"])
week_idx = week.set_index(["zip", "crime", "date"])["probability"]

now = pd.Timestamp.now(tz="America/Chicago").normalize().tz_localize(None)
start, end = pd.Timestamp(b["window_start"]), pd.Timestamp(b["window_end"])
data_through, mature_through = pd.Timestamp(b["data_through"]), pd.Timestamp(b["mature_through"])
ALL_ZIPS = sorted(zip_info)
months = sorted(hist.month.unique())
categories = [ANY] + list(b["crimes"])
last_month_partial = insights.month_is_partial(months[-1], mature_through)

if now > end:
    st.error(f"The saved forecast window ended {end:%b %d}. New data has not been published since "
             f"{data_through:%b %d}; treat these probabilities as historical.")
elif (now - data_through).days > 3:
    st.warning(f"Data is {(now - data_through).days} days old (reports through {data_through:%b %d}).")

with st.expander("Data freshness & notes"):
    st.write(f"Reports through **{data_through:%Y-%m-%d}** · history used for forecasts through **{mature_through:%Y-%m-%d}** "
             f"· forecast window **{start:%b %d}–{end:%b %d, %Y}** · model **{b['name']}** · built {b['generated_at'][:16].replace('T', ' ')} UTC")
    late = b.get("late_excluded_share")
    late_txt = f" ({late:.1%} of records)" if late is not None else ""
    st.markdown(
        f"- Incidents reported more than {model.MATURITY} days after they occurred are excluded{late_txt}, which biases counts slightly low.\n"
        f"- The most recent {model.MATURITY} days are held out of history because reports are still arriving; "
        "forecasts use the newest *mature* history.\n"
        "- Probabilities are the chance of **at least one** report in a ZIP and category, not expected counts. "
        "The 7-day chance multiplies daily complements and assumes independent days.\n"
        "- Dallas PD only covers the City of Dallas. ZIPs mostly outside the city are greyed out by default.")
    if setting("CRIMEPULSE_ALLOW_BUILD") == "1" and st.button("Rebuild data and forecasts in this session"):
        try:
            with st.spinner("Downloading and rebuilding…"):
                pipeline.main(["model", "--refresh"])
            st.cache_data.clear(); st.cache_resource.clear()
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
        plan = planner.plan_request(question, ctx)
        key = setting("OPENAI_API_KEY")
        if key and st.session_state.llm_calls < 20:
            try:
                st.session_state.llm_calls += 1
                plan = planner.llm_plan(question, plan, ctx, key, setting("OPENAI_MODEL", "gpt-4.1-mini"))
            except Exception:
                st.warning("Optional AI planner unavailable; using the local planner.")
        plan, note = planner.validate_plan(plan, ALL_ZIPS, categories, start, end)
        st.session_state.update(area=plan["area"], event_category=plan["category"], panel=plan["panel"],
                                layer=plan["layer"], comparison=plan["compare"], ranking=plan["top"],
                                forecast_day=pd.Timestamp(plan["date"]).date())
        cat_p7 = p7[p7.crime.eq(plan["category"])].set_index("zip").probability
        rank = insights.rank_of(cat_p7, plan["area"])
        answer = insights.short_answer(area=plan["area"], category=plan["category"], horizon=plan["horizon"],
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
        st.session_state.comparison = picked[: planner.MAX_COMPARE] if len(picked) > 1 else []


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
                st.metric(f"{category} · {day_ts:%a %b %d}", insights.pct(lookup_daily(selected, category, day_ts)))
                st.metric("Next 7 days (approx.)", insights.pct(lookup_p7(selected, category)))
                show_chart(forecast_line(selected), "forecast_line_panel")
                cats = localpred[localpred.crime.ne(ANY)].assign(percent=lambda x: 100 * x.probability).nlargest(10, "percent").sort_values("percent")
                show_chart(px.bar(cats, x="percent", y="crime", orientation="h"), "forecast_bar_panel")
        elif tab == "AI analyst":
            st.caption("Deterministic analysis of computed statistics · an LLM, if configured, only helps parse your question")
            if selected == "All Dallas County":
                st.info("Enter or click a ZIP to generate a location intelligence report.")
            else:
                zp = p7[p7.zip.eq(selected) & p7.crime.ne(ANY)].nlargest(3, "probability")
                for line in insights.build_brief(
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

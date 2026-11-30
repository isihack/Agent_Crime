from pathlib import Path
import json
import streamlit as st
import importlib.util

st.set_page_config(page_title='CrimePulse AI', page_icon='🌐', layout='wide')
REQUIREMENTS = """streamlit>=1.40,<2
plotly>=6.0,<7
pandas>=2.1,<3
numpy>=1.26,<3
scikit-learn>=1.4,<2
joblib>=1.3
geopandas>=1.0
requests>=2.31"""
missing_packages = [m for m in ('joblib','pandas','plotly','sklearn','numpy','geopandas','requests') if importlib.util.find_spec(m) is None]
if missing_packages:
    st.error('Missing Python dependencies: ' + ', '.join(missing_packages))
    st.info('Commit requirements.txt beside app.py in your GitHub repository, then reboot the app.')
    st.code(REQUIREMENTS, language='text')
    st.download_button('Download requirements.txt', REQUIREMENTS, 'requirements.txt')
    st.stop()
import joblib
import pandas as pd
import plotly.express as px
import sklearn


ROOT=Path(__file__).resolve().parent
st.markdown("""<style>
.stApp {background:#09090b;color:#fafafa} .block-container{max-width:100%;padding:1rem 1.2rem} [data-testid="stHeader"]{background:#09090b} [data-testid="stSidebar"]{background:#16161c} [data-testid="stMetric"]{background:#232329;padding:12px;border-radius:8px} [data-testid="stVerticalBlockBorderWrapper"]{border-color:#303036} .stButton button{border-color:#facc15} .stButton button[kind="primary"]{background:#facc15;color:#111} </style>""",unsafe_allow_html=True)
st.markdown('### 🟡 CrimePulse AI  /  Dallas  /  Intelligence')

from pathlib import Path
import requests
import geopandas as gpd

ROOT = Path(__file__).resolve().parent

def download(url, name):
    path = ROOT / name
    if not path.exists():
        with requests.get(url,stream=True,timeout=180) as response:
            response.raise_for_status()
            temp=path.with_suffix('.part')
            with temp.open('wb') as f:
                for chunk in response.iter_content(1024*1024): f.write(chunk)
            temp.replace(path)
    return path

def prepare():
    county = download('https://www2.census.gov/geo/tiger/GENZ2024/shp/cb_2024_us_county_500k.zip','county_source.zip')
    zcta = download('https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_us_zcta520_500k.zip','zcta_source.zip')
    c = gpd.read_file(county).to_crs(4326)
    d = c[c.GEOID.eq('48113')][['geometry']]
    if d.empty: raise ValueError("Dallas County boundary not found")
    import pyogrio
    info = pyogrio.read_info(zcta)
    bounds = tuple(d.to_crs(info["crs"]).total_bounds)
    z = gpd.read_file(zcta,bbox=bounds).to_crs(4326)
    z = z.rename(columns={'ZCTA5CE20':'zip'})[['zip','geometry']]
    z = gpd.clip(z,d,keep_geom_type=True)
    z = z[~z.geometry.is_empty].copy()
    if z.empty: raise ValueError("No Dallas ZIP geometries found")
    pts=z.geometry.representative_point()
    z['latitude']=pts.y; z['longitude']=pts.x
    z.to_file(ROOT/'dallas_zip_codes.geojson',driver='GeoJSON')
    print(f'Exported {len(z)} Dallas County ZCTA regions.')


import numpy as np
import pandas as pd

ANY = 'Any covered crime'

def predict(bundle, day):
    day = pd.Timestamp(day).normalize()
    origin = pd.Timestamp(bundle['origin'])
    if not 1 <= (day-origin).days <= 7:
        raise ValueError('Select a day in the saved Sunday-origin forecast week.')
    categories = bundle['crimes'] + [ANY]
    n = len(categories)
    inputs = dict(bundle['history'])
    inputs.update(same_weekday=bundle['weekday_history'][day.dayofweek], weekday=day.dayofweek,
                  month=day.month, category=np.tile(np.arange(n),len(bundle['zips'])))
    x = pd.DataFrame(inputs)[bundle['input_columns']]
    name = bundle['name']
    if name == 'Gradient boosting':
        p = bundle['estimator'].predict_proba(x)[:,1]
    elif name in ['Logistic regression','PCA + logistic regression']:
        p = bundle['estimator'].predict_proba(x[bundle['linear_columns']])[:,1]
    elif name == 'Seasonal frequency blend':
        p = np.clip(.5*x.p365+.25*x.p84+.25*x.same_weekday,.0001,.9999).to_numpy()
    elif name == 'ZIP annual frequency':
        p = np.clip(x.p365,.0001,.9999).to_numpy()
    else:
        raise ValueError(f'Unknown model: {name}')
    p = np.asarray(p).reshape(-1,n).copy()
    p[:,-1] = np.maximum(p[:,-1],p[:,:-1].max(axis=1))
    return pd.DataFrame({'zip':np.repeat(bundle['zips'],n),'crime':np.tile(categories,len(bundle['zips'])),'probability':p.ravel()})

def build_assets():
    from pathlib import Path
    from urllib.parse import urlencode
    import pandas as pd
    import numpy as np



    source = "https://www.dallasopendata.com/resource/qv6i-rri7"
    file = ROOT / "dallas_2024_2026.csv.gz"
    fields = "incidentnum,servyr,city,state,zip_code,incident_address,reporteddate,date1,offincident,nibrs_code,nibrs_crime,nibrs_type,nibrs_group,weaponused"
    where = "servyr in (2024,2025,2026)"
    if not file.exists():
        count_url = source + ".csv?" + urlencode({"$select":"count(*) AS n", "$where":where})
        expected = int(pd.read_csv(count_url).iloc[0,0])
        pages = []
        for offset in range(0, expected, 25000):
            query = urlencode({"$select": ":id as source_row," + fields, "$where":where,
                               "$limit":25000, "$offset":offset, "$order":":id"})
            pages.append(pd.read_csv(source + ".csv?" + query, dtype="string"))
        downloaded = pd.concat(pages, ignore_index=True)
        if len(downloaded) != expected or downloaded["source_row"].nunique() != expected:
            raise ValueError("The source changed during download. Rerun the cell.")
        temp = file.with_suffix(".part")
        downloaded.to_csv(temp, compression="gzip", index=False)
        temp.replace(file)
    raw = pd.read_csv(file, dtype="string")
    print(f"Source rows: {len(raw):,}")

    d = raw.copy()
    for col in ["city", "state", "offincident", "nibrs_code", "nibrs_group", "nibrs_crime", "incident_address"]:
        d[col] = d[col].str.strip().str.upper().str.replace(r"\s+", " ", regex=True)
    city_counts = d["city"].value_counts(dropna=False)
    d = d.loc[d["city"].eq("DALLAS").fillna(False)].copy()
    assert d["city"].eq("DALLAS").all()
    d["zip"] = d["zip_code"].str.extract(r"^(\d{5})(?:-\d{4}|\.0+)?$", expand=False).replace("00000",pd.NA)
    d["day"] = pd.to_datetime(d["date1"].str[:10], errors="coerce")
    d["report_day"] = pd.to_datetime(d["reporteddate"].str[:10], errors="coerce")
    today = pd.Timestamp.now(tz="America/Chicago").normalize().tz_localize(None)
    latest_report = d.loc[d["report_day"].le(today), "report_day"].max()
    data_through = min(today - pd.Timedelta(days=1), latest_report - pd.Timedelta(days=1))
    maturity = 14
    mature_through = data_through - pd.Timedelta(days=maturity)
    print(f"Dallas rows: {len(d):,}; other or missing city: {len(raw)-len(d):,}")
    print(f"Using reports through {data_through.date()}; fully observed occurrence targets through {mature_through.date()}.")

    code = d["nibrs_code"].fillna("")
    offense = d["offincident"].fillna("")
    group = d["nibrs_group"].fillna("")
    eligible = (group.eq("A") & ~code.isin(["", "09C", "999"])) | (
        group.eq("B") & (~code.isin(["", "90Z", "999"]) | d["nibrs_crime"].eq("PUBLIC INTOXICATION").fillna(False)))
    discharge = offense.str.contains(r"DISCHARG(?:E|ING).*?(?:FIREARM|GUN)|(?:DRIVE[- ]BY|NON[- ]?FATAL) SHOOTING", regex=True)
    discharge &= ~offense.str.contains(r"DISCHARGE/DISPLAY|ATTEMPT|INVESTIGATION", regex=True)
    conditions = [
        code.eq("09A"), discharge, code.eq("240"), code.isin(["23F","23G"]), code.eq("23C"), code.str.startswith("23"), code.eq("220"),
        code.eq("120"), code.str.startswith("13"), code.eq("290"), code.str.startswith("35"),
        code.str.startswith("26") | code.isin(["250","270"]), code.eq("520"), code.eq("90J"), code.eq("90D"),
        d["nibrs_crime"].eq("PUBLIC INTOXICATION").fillna(False), code.eq("90C"), code.eq("200")]
    d["crime"] = np.select([c.fillna(False).to_numpy(dtype=bool) for c in conditions],
        ["Murder / nonnegligent manslaughter", "Shooting / firearm discharge", "Motor vehicle theft",
         "Theft from a vehicle / vehicle parts", "Shoplifting", "Other theft", "Burglary", "Robbery", "Assault / intimidation", "Vandalism",
         "Drug offense", "Fraud / forgery", "Other weapon offense", "Trespassing", "Driving under the influence",
         "Public intoxication", "Disorderly conduct", "Arson"], default="Other coded offense")
    d.loc[~eligible, "crime"] = pd.NA
    print(f"Rows outside the crime definition: {d['crime'].isna().sum():,}")

    usable = d.dropna(subset=["crime", "incidentnum", "zip", "day", "report_day"]).copy()
    usable = usable[usable["report_day"].le(data_through) & usable["day"].ge("2024-01-01")].copy()
    usable["delay"] = (usable["report_day"] - usable["day"]).dt.days
    print(f"Rows with negative reporting delay: {usable['delay'].lt(0).sum():,}; over 14 days: {usable['delay'].gt(maturity).sum():,}")
    usable = usable[usable["delay"].between(0,maturity)].copy()
    keys = usable.groupby("incidentnum")[["day","zip"]].nunique()
    conflicts = keys.index[(keys > 1).any(axis=1)]
    usable = usable.loc[~usable["incidentnum"].isin(conflicts)]
    events = usable.sort_values("report_day").drop_duplicates(["incidentnum","crime"]).copy()
    assert not events.duplicated(["incidentnum","crime"]).any()
    # Fix eligible ZIPs before model training. Avoid unsupported estimates from a handful of reports.
    seed_rows = events[events["report_day"].lt("2024-07-01")]
    coverage = seed_rows.groupby("zip")["incidentnum"].nunique()
    zips = sorted(coverage[coverage >= 20].index)
    crimes = sorted(seed_rows["crime"].unique())
    events = events[events["zip"].isin(zips) & events["crime"].isin(crimes)].copy()
    print(f"Excluded conflicting incident IDs: {len(conflicts):,}. Forecast coverage: {len(zips)} ZIPs and {len(crimes)} categories.")
    print(f"Included incident–category records: {len(events):,}. Distinct incident IDs: {events['incidentnum'].nunique():,}.")

    # Each column is one ZIP and one crime category. Add an independent any-crime outcome.
    any_event = events.drop_duplicates("incidentnum").copy()
    any_event["crime"] = "Any covered crime"
    history_events = pd.concat([events, any_event], ignore_index=True)
    pairs = pd.MultiIndex.from_product([zips, crimes + ["Any covered crime"]], names=["zip","crime"])
    days = pd.date_range("2024-01-01", mature_through, freq="D")
    counts = (history_events.groupby(["day","zip","crime"]).size().unstack(["zip","crime"],fill_value=0)
              .reindex(index=days, columns=pairs, fill_value=0))
    daily = (counts > 0).astype("float32")
    history = {}
    for window in [28, 84, 365]:
        history[f"p{window}"] = daily.rolling(window, min_periods=1).mean().to_numpy(dtype="float32")
    history["count84"] = counts.rolling(84,min_periods=1).mean().to_numpy(dtype="float32")
    # Same-weekday rates are computed separately and carried forward only after that weekday ends.
    weekday_history = {}
    for weekday in range(7):
        same = daily[daily.index.dayofweek == weekday].rolling(26,min_periods=1).mean()
        weekday_history[weekday] = same.reindex(days,method="ffill").to_numpy(dtype="float32")
    zip_values = pairs.get_level_values("zip").to_numpy()
    crime_values = pairs.get_level_values("crime").to_numpy()
    pair_n = len(pairs)

    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (brier_score_loss, average_precision_score, log_loss,
                                 precision_score, recall_score, f1_score, roc_auc_score)

    # Simulate forecasts from the end of the preceding Sunday for Monday through Sunday.
    # Each ZIP–category outcome includes all days, including days with zero recorded events.
    forecast_days = days[days >= "2024-07-01"]
    origin = forecast_days - pd.to_timedelta(forecast_days.dayofweek + 1, unit="D")
    indices = days.get_indexer(origin - pd.Timedelta(days=maturity))
    assert (indices >= 0).all()
    parts = {}
    for name, values in history.items():
        parts[name] = values[indices].ravel()
    parts["same_weekday"] = np.stack([weekday_history[w][idx] for w,idx in zip(forecast_days.dayofweek,indices)]).ravel()
    parts["weekday"] = np.repeat(forecast_days.dayofweek, pair_n)
    parts["month"] = np.repeat(forecast_days.month, pair_n)
    parts["category"] = np.tile(pd.Categorical(crime_values, categories=crimes+["Any covered crime"]).codes, len(forecast_days))
    X = pd.DataFrame(parts)
    yy = daily.loc[forecast_days].to_numpy().ravel().astype(int)
    date_index = np.repeat(forecast_days.to_numpy(), pair_n)
    is_type = np.tile(crime_values != "Any covered crime",len(forecast_days))
    train = date_index < np.datetime64("2026-01-01")
    val = (date_index >= np.datetime64("2026-01-19")) & (date_index < np.datetime64("2026-06-01"))
    test = date_index >= np.datetime64("2026-06-15")
    # The 14-day gaps allow outcomes used for fitting or validation to finish maturing.
    if not (train.any() and val.any() and test.any()):
        raise ValueError("Insufficient data for the original training, validation and test windows.")
    features = list(X.columns)
    log_features = ["p28", "p84", "p365", "count84", "same_weekday"]
    from sklearn.pipeline import make_pipeline
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    pca_model = make_pipeline(StandardScaler(), PCA(n_components=0.95, svd_solver="full"),
                              LogisticRegression(max_iter=500))
    pca_model.fit(X.loc[train, log_features], yy[train])
    logit = LogisticRegression(max_iter=500)
    logit.fit(X.loc[train, log_features], yy[train])
    boost = HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=15, min_samples_leaf=150,
        learning_rate=0.08, l2_regularization=3, categorical_features=["category"], early_stopping=False, random_state=42)
    boost.fit(X.loc[train], yy[train])
    base = np.clip(X["p365"].to_numpy(), 0.0001, 0.9999)
    season = np.clip(0.5*X["p365"] + 0.25*X["p84"] + 0.25*X["same_weekday"],0.0001,0.9999).to_numpy()
    probs = {"ZIP annual frequency": base, "Seasonal frequency blend": season,
             "PCA + logistic regression": pca_model.predict_proba(X[log_features])[:,1],
             "Logistic regression": logit.predict_proba(X[log_features])[:,1],
             "Gradient boosting": boost.predict_proba(X)[:,1]}
    # Any occurrence includes every individual crime category.
    for name, probability in probs.items():
        cube = np.asarray(probability).reshape(-1,len(zips),len(crimes)+1).copy()
        cube[:,:,-1] = np.maximum(cube[:,:,-1],cube[:,:,:-1].max(axis=2))
        probs[name] = cube.ravel()
    metrics = []
    for name, prob in probs.items():
        for period, mask in [("Validation",val & is_type), ("Test",test & is_type)]:
            actual, score = yy[mask], prob[mask]
            metrics.append([name, period, brier_score_loss(actual,score),log_loss(actual,score,labels=[0,1]),
                            average_precision_score(actual,score),roc_auc_score(actual,score)])
    metrics = pd.DataFrame(metrics,columns=["Model","Period","Brier loss","Log loss","Average precision","ROC AUC"])
    winner = metrics[metrics["Period"].eq("Validation")].sort_values(["Brier loss","Log loss"]).iloc[0]["Model"]
    print(f"Model selected by validation Brier loss: {winner}")
    chosen_model = {"Gradient boosting":boost,"Logistic regression":logit,"PCA + logistic regression":pca_model}.get(winner)
    # Export dashboard assets after running the preceding model cells.
    from pathlib import Path
    import sklearn
    import joblib
    root = ROOT
    origin = data_through - pd.Timedelta(days=(data_through.dayofweek + 1) % 7)
    idx = days.get_loc(origin - pd.Timedelta(days=maturity))
    asset = {"name":winner,"estimator":chosen_model,"input_columns":features,"linear_columns":log_features,
             "zips":zips,"crimes":crimes,"data_through":data_through,"origin":origin,
             "history_through":days[idx],"history":{k:v[idx] for k,v in history.items()},
             "weekday_history":{k:v[idx] for k,v in weekday_history.items()},"sklearn_version":sklearn.__version__}
    joblib.dump(asset,root / "dashboard_model.joblib",compress=3)
    # No individual addresses or incident identifiers are exported.
    e = events[events.day.le(mature_through)]
    monthly = e.groupby([e.day.dt.to_period("M").astype(str),"zip","crime"]).incidentnum.nunique().rename("count").reset_index().rename(columns={"day":"month"})
    any_month = e.groupby([e.day.dt.to_period("M").astype(str),"zip"]).incidentnum.nunique().rename("count").reset_index().rename(columns={"day":"month"})
    any_month["crime"] = "Any covered crime"
    pd.concat([monthly,any_month],ignore_index=True).to_csv(root / "historical_summary.csv",index=False)
    metrics.to_csv(root / "model_metrics.csv",index=False)
    print("Dashboard assets exported. scikit-learn version:",sklearn.__version__)


@st.cache_data
def load_tables():
    return pd.read_csv(ROOT/'historical_summary.csv',dtype={'zip':str}),pd.read_csv(ROOT/'model_metrics.csv'),json.loads((ROOT/'dallas_zip_codes.geojson').read_text())
@st.cache_resource
def load_model():
    return joblib.load(ROOT/'dashboard_model.joblib')
required=['historical_summary.csv','model_metrics.csv','dallas_zip_codes.geojson','dashboard_model.joblib']
missing=[f for f in required if not (ROOT/f).exists()]
if missing:
    st.info('First-run setup downloads public Dallas records and Census geography, then trains the original notebook models. This may take several minutes and substantial memory.')
    if st.button('Prepare dashboard', type='primary'):
        try:
            with st.spinner('Preparing geography and training models…'):
                if not (ROOT/'dallas_zip_codes.geojson').exists(): prepare()
                if any(not (ROOT/f).exists() for f in required if f != 'dallas_zip_codes.geojson'): build_assets()
            st.rerun()
        except Exception as exc:
            st.error(f'Setup failed: {exc}')
    st.stop()
try:
    hist,metrics,geo=load_tables(); b=load_model()
except Exception as exc:
    st.error(f"Cannot load dashboard assets: {exc}. Rebuild assets with matching dependencies.")
    st.stop()
if b['sklearn_version']!=sklearn.__version__:
    st.error('Install the same scikit-learn version used to export the model: '+b['sklearn_version']); st.stop()

import plotly.graph_objects as go
origin=pd.Timestamp(b['origin']); start=origin+pd.Timedelta(days=1); end=origin+pd.Timedelta(days=7)
all_zips=sorted({f['properties']['zip'] for f in geo['features']})
months=sorted(hist.month.unique()); categories=[ANY]+list(b['crimes'])
left,center,right=st.columns([1.15,4.6,1.65],gap='small')
with left:
    with st.container(border=True):
        st.markdown('**Event filters**')
        selected=st.selectbox('Geographic area',['All Dallas County']+all_zips)
        period=st.select_slider('Historical months',options=months,value=(months[0],months[-1]))
        st.caption('Data source: Dallas Police Department')
        category=st.selectbox('Event type',categories)
        mode=st.radio('Map layer',['Historical density','Daily forecast'])
        day=st.date_input('Forecast date',start.date(),min_value=start.date(),max_value=end.date())
        basemap=st.radio('Basemap',['Satellite','Dark streets'])
        st.caption('ZIP-level analysis only; no incident coordinates or radius estimates.')
filtered=hist[hist.month.between(*period)]
local=filtered if selected=='All Dallas County' else filtered[filtered.zip.eq(selected)]
pred=predict(b,day)
if mode=='Daily forecast':
    values=pred[pred.crime.eq(category)].set_index('zip').probability*100; label='Daily probability (%)'; maximum=100
else:
    values=filtered[filtered.crime.eq(category)].groupby('zip')['count'].sum().reindex(b['zips'],fill_value=0); label='Reported incidents'; maximum=max(1,float(values.max()))
mapdf=pd.DataFrame({'zip':all_zips}); mapdf['value']=mapdf.zip.map(values)
valid=mapdf.dropna(subset=['value']); absent=mapdf[mapdf.value.isna()]
fig=go.Figure()
for frame,scale,opacity,show in [(absent,[[0,'#777780'],[1,'#777780']],.25,False),(valid,[[0,'#172554'],[.25,'#38bdf8'],[.6,'#818cf8'],[1,'#db2777']],.62,True)]:
    if not frame.empty:
        fig.add_trace(go.Choroplethmap(geojson=geo,locations=frame.zip,z=frame.value.fillna(0),featureidkey='properties.zip',colorscale=scale,zmin=0,zmax=maximum,marker_opacity=opacity,marker_line_width=.7,showscale=show,colorbar=dict(title=label,orientation='h',x=.5,y=.02,len=.55),hovertemplate='ZIP %{location}<br>'+ (label+': %{z:.2f}' if show else 'No model coverage')+'<extra></extra>'))
lat,lon=32.77,-96.78
if selected in all_zips:
    props=next(f['properties'] for f in geo['features'] if f['properties']['zip']==selected); lat,lon=props['latitude'],props['longitude']
    fig.add_trace(go.Scattermap(lat=[lat],lon=[lon],mode='markers',marker=dict(size=15,color='#facc15'),text=[selected],hovertemplate='ZIP %{text} reference point<extra></extra>'))
style='carto-darkmatter'; layers=[]
if basemap=='Satellite':
    style='white-bg'; layers=[dict(below='traces',sourcetype='raster',source=['https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}'],sourceattribution='Esri World Imagery')]
fig.update_layout(map=dict(style=style,layers=layers,center=dict(lat=lat,lon=lon),zoom=9 if selected=='All Dallas County' else 11),height=730,margin=dict(l=0,r=0,t=0,b=0),paper_bgcolor='#09090b',font_color='white',showlegend=False)
with center:
    st.plotly_chart(fig,use_container_width=True,config={'displayModeBar':False})
    st.caption('ZIP-area aggregates, not exact incident locations. Gray = no model coverage. Census ZCTAs approximate ZIP boundaries. Satellite imagery © Esri and contributors.')
    st.caption(f"Reports through {pd.Timestamp(b['data_through']):%Y-%m-%d} · Forecast {start:%b %d}–{end:%b %d, %Y}")
    if pd.Timestamp.today().normalize()>end: st.warning('Saved forecast is historical, not a current outlook.')
series=local[local.crime.eq(category)].groupby('month')['count'].sum().reindex([m for m in months if period[0]<=m<=period[1]],fill_value=0)
covered=selected=='All Dallas County' or selected in b['zips']
localpred=pred[pred.zip.eq(selected)]
def chart(f):
    f.update_layout(template='plotly_dark',paper_bgcolor='#16161c',plot_bgcolor='#16161c',height=300,margin=dict(l=5,r=5,t=20,b=5)); st.plotly_chart(f,use_container_width=True)
with right:
    with st.container(border=True):
        tab=st.radio('Intelligence panel',['Overview','Trend analysis','Breakdown','Forecast','AI analyst','Model quality'],horizontal=True,label_visibility='collapsed')
        st.markdown('**'+tab+' · '+selected+'**')
        if not covered: st.info('No supported model history for this ZIP.')
        elif tab=='Overview':
            st.metric('Reported events',f'{series.sum():,}')
            if len(series)>1 and series.iloc[-2]>0: st.metric('Last selected month',f'{series.iloc[-1]:,}',f'{(series.iloc[-1]/series.iloc[-2]-1)*100:+.1f}% vs prior month')
            st.caption('Last month may be incomplete.')
            st.metric('Forecast horizon','7 days')
            st.write('Selected model: '+b['name'])
        elif tab=='Trend analysis': chart(px.line(series.rename('count').reset_index(),x='month',y='count',markers=True))
        elif tab=='Breakdown': chart(px.bar(local[local.crime.ne(ANY)].groupby('crime',as_index=False)['count'].sum().sort_values('count'),x='count',y='crime',orientation='h'))
        elif tab=='Forecast':
            if selected=='All Dallas County': st.info('Select a ZIP for daily probabilities; county probabilities are not inferred from ZIP probabilities.')
            else:
                st.metric('Any covered crime',f"{localpred.loc[localpred.crime.eq(ANY),'probability'].iloc[0]:.1%}")
                week=pd.concat([predict(b,d).assign(date=d) for d in pd.date_range(start,end)])
                chart(px.line(week[week.zip.eq(selected)&week.crime.eq(category)].assign(percent=lambda x:100*x.probability),x='date',y='percent',markers=True,range_y=[0,100]))
                chart(px.bar(localpred[localpred.crime.ne(ANY)].assign(percent=lambda x:100*x.probability).sort_values('percent'),x='percent',y='crime',orientation='h'))
        elif tab=='AI analyst':
            st.caption('Local analytical assistant · rule-based, no LLM required')
            task=st.selectbox('Analysis request',['Summarize selected area','Compare monthly counts','Explain forecast'])
            if st.button('Analyze',type='primary'):
                if task=='Explain forecast':
                    if selected=='All Dallas County': st.info('Select a supported ZIP first.')
                    else:
                        top=localpred[localpred.crime.ne(ANY)].nlargest(3,'probability'); st.write('Leading modeled categories:'); st.dataframe(top[['crime','probability']].assign(probability=lambda x:x.probability.map('{:.1%}'.format)),hide_index=True)
                else:
                    st.write(f'{selected}: {series.sum():,} reported events for {category} in the selected months.')
                    if len(series)>1: st.write(f'Last two selected months: {series.iloc[-2]:,} and {series.iloc[-1]:,}. Reporting maturity and incomplete months can affect comparisons.')
                st.caption('Area-level reported events, not personal risk.')
        else: st.dataframe(metrics,hide_index=True)
        st.download_button('Export historical summary',local.to_csv(index=False),'crimepulse_summary.csv','text/csv')
    st.caption('Reported crime reflects reporting and policing practices. Forecasts are not guarantees or individual risk assessments.')

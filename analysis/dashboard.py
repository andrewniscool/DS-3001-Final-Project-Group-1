"""One-file interactive dashboard (Plotly inlined, works offline)."""
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from . import modeling as M

BLUE, ORANGE, AQUA, GREY, INK, MUTED = "#257de0", "#f47230", "#00b894", "#b7bcc4", "#191919", "#666666"
SEQ = [[0, "#eaf2fc"], [.25, "#a9cdf5"], [.5, "#5ea3ec"], [.75, "#257de0"], [1, "#0d3f7a"]]
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTHS = {"2025-01": "Jan", "2025-04": "Apr", "2025-07": "Jul", "2025-10": "Oct"}
NAMES = {"pred_global": "Global mean", "pred_zone": "Zone mean", "pred_zhd": "Zone x hour x weekday mean",
         "pred_glm_W0": "Poisson GLM (no weather)", "pred_glm_W2": "Poisson GLM (+ weather)",
         "pred_lgb_W0": "LightGBM (no weather)", "pred_lgb_W1": "LightGBM (+ temperature)",
         "pred_lgb_W2": "LightGBM (+ temperature + precipitation)",
         "pred_adj_T": "Baseline x temperature adjustment", "pred_adj_P": "Baseline x rainfall adjustment",
         "pred_adj_TP": "Baseline x temperature + rainfall adjustment"}
MAINK, BASEK = "pred_adj_P", "pred_zhd"
CFG = {"displaylogo": False, "responsive": True}
Y = M.Y


def _style(fig, title, h=400, legend=True):
    fig.update_layout(title=dict(text=title, x=0, font=dict(size=15, color=INK)), height=h, template="simple_white",
                      font=dict(family="Inter, Segoe UI, Arial", size=12, color=MUTED), margin=dict(l=60, r=20, t=55, b=50),
                      showlegend=legend, legend=dict(orientation="h", y=-0.22, x=0), hovermode="closest")
    fig.update_xaxes(gridcolor="#eceef1", zeroline=False); fig.update_yaxes(gridcolor="#eceef1", zeroline=False)
    return fig


def _h(fig):
    return fig.to_html(full_html=False, include_plotlyjs=False, config=CFG)


def _f(x, d=2):
    return f"{x:,.{d}f}"


def _verdict(d):
    lo, hi = d["dMAE_ci"]
    return "improved" if hi < 0 else ("worsened" if lo > 0 else "did not clearly change")


def build_dashboard(root, R, D, geojson=None):
    P, T, df = D["P"], D["T"], D["df"]
    mP = R["P"]["metrics"]; wd = R["P"]["weather_diffs"]
    main, base = mP[MAINK], mP[BASEK]
    zname = {z["zone_id"]: f"{z['zone_name']} ({z['borough']})" for z in R["zones"]}
    figs = {}

    # ---------------- overview
    order = sorted(mP, key=lambda k: -mP[k]["MAE"])
    col = [BLUE if k == MAINK else ORANGE if k == BASEK else GREY for k in order]
    f = go.Figure(go.Bar(y=[NAMES[k] for k in order], x=[mP[k]["MAE"] for k in order], orientation="h", marker_color=col,
                         error_x=dict(type="data", symmetric=False, array=[mP[k]["MAE_ci"][1] - mP[k]["MAE"] for k in order],
                                      arrayminus=[mP[k]["MAE"] - mP[k]["MAE_ci"][0] for k in order]),
                         customdata=[[mP[k]["R2"], mP[k]["RMSE"]] for k in order],
                         hovertemplate="%{y}<br>MAE %{x:.2f}<br>R² %{customdata[0]:.3f}<br>RMSE %{customdata[1]:.2f}<extra></extra>"))
    _style(f, "Held-out error by model: MAE in pickups per zone-hour (lower is better; bars = 95% CI)", 420, False)
    f.update_xaxes(title="Mean absolute error"); figs["ov_models"] = f

    wk = P[(P.hour_start_local >= "2025-07-14") & (P.hour_start_local < "2025-07-21")]
    c = wk.groupby("hour_start_local").agg(y=(Y, "sum"), p=("pred_adj_P", "sum"), b=("pred_zhd", "sum")).reset_index()
    f = go.Figure()
    f.add_scatter(x=c.hour_start_local, y=c.y, name="Actual", line=dict(color=INK, width=2))
    f.add_scatter(x=c.hour_start_local, y=c.p, name="Baseline x rainfall adjustment", line=dict(color=BLUE, width=2))
    f.add_scatter(x=c.hour_start_local, y=c.b, name="Baseline (zone x hour x weekday mean)", line=dict(color=ORANGE, width=1.5, dash="dot"))
    _style(f, "Citywide pickups, held-out week of 14 July 2025 (model never saw July)", 420)
    f.update_yaxes(title="Pickups per hour (all zones)"); figs["ov_week"] = f

    # ---------------- patterns
    city = df.groupby("hour_start_utc").agg(total=(Y, "sum"), dow=("day_of_week", "first"), hod=("hour", "first"),
                                            month=("month", "first"), date=("date", "first")).reset_index()
    hm = city.groupby(["dow", "hod"]).total.mean().unstack()
    f = go.Figure(go.Heatmap(z=hm.values, x=list(range(24)), y=DAYS, colorscale=SEQ, colorbar=dict(title="pickups/h"),
                             hovertemplate="%{y} %{x}:00<br>%{z:,.0f} pickups/hour<extra></extra>"))
    _style(f, "Average citywide pickups by weekday and hour (all four months)", 380, False)
    f.update_xaxes(title="Hour of day", dtick=2); f.update_yaxes(autorange="reversed"); figs["pat_heat"] = f

    daily = city.groupby(["month", "date"]).total.sum().reset_index()
    f = go.Figure()
    for m, colr in zip(MONTHS, [BLUE, ORANGE, AQUA, "#6a4ce2"]):
        g = daily[daily.month == m]
        f.add_scatter(x=g.date, y=g.total, name=MONTHS[m], mode="lines+markers", line=dict(color=colr, width=2), marker=dict(size=4))
    _style(f, "Daily pickups in each sampled month", 380); f.update_yaxes(title="Pickups per day"); figs["pat_daily"] = f

    lk = pd.DataFrame(R["zones"])
    d2 = df.merge(lk[["zone_id", "borough"]], on="zone_id").assign(wkd=lambda x: np.where(x.day_of_week >= 5, "Weekend", "Weekday"))
    nd = d2.groupby("wkd").date.nunique()
    bh = d2.groupby(["borough", "wkd", "hour"])[Y].sum()
    f = go.Figure(); bc = {"Manhattan": BLUE, "Brooklyn": ORANGE, "Queens": AQUA}
    for b in bc:
        for w, dash in (("Weekday", "solid"), ("Weekend", "dot")):
            s = (bh[b][w] / nd[w]).reindex(range(24), fill_value=0)
            f.add_scatter(x=list(range(24)), y=s.values, name=f"{b} - {w}", line=dict(color=bc[b], dash=dash, width=2))
    _style(f, "Pickups by hour: the three largest boroughs", 380); f.update_xaxes(title="Hour of day", dtick=2)
    f.update_yaxes(title="Avg pickups per hour (borough)"); figs["pat_borough"] = f

    zt = df.groupby("zone_id")[Y].mean().sort_values(ascending=False).head(15)[::-1]
    f = go.Figure(go.Bar(y=[zname.get(z, str(z)) for z in zt.index], x=zt.values, orientation="h", marker_color=BLUE,
                         hovertemplate="%{y}<br>%{x:.1f} pickups per hour<extra></extra>"))
    _style(f, "15 busiest zones (mean pickups per hour)", 460, False); figs["pat_top"] = f

    # ---------------- map
    zids = sorted(df.zone_id.unique())
    wkd = np.where(df.day_of_week >= 5, "Weekend", "Weekday")
    zt2 = df.assign(w=wkd).groupby(["w", "hour", "zone_id"])[Y].mean()
    opts = [(w, h) for w in ("Weekday", "Weekend") for h in range(24)]
    arr = {o: zt2.loc[o].reindex(zids, fill_value=0).values for o in opts}
    zmax = np.log10(1 + max(a.max() for a in arr.values()))
    tv = [v for v in (0, 1, 3, 10, 30, 100, 300, 1000) if np.log10(1 + v) <= zmax]
    if geojson:
        o0 = ("Weekday", 8)
        f = go.Figure(go.Choroplethmap(geojson=geojson, locations=zids, z=np.log10(1 + arr[o0]), customdata=arr[o0],
                                       text=[zname.get(z, z) for z in zids], zmin=0, zmax=zmax, colorscale=SEQ,
                                       marker_opacity=.8, marker_line_width=.4,
                                       colorbar=dict(title="pickups/h", tickvals=[np.log10(1 + v) for v in tv], ticktext=[str(v) for v in tv]),
                                       hovertemplate="%{text}<br>%{customdata:.1f} pickups per hour<extra></extra>"))
        f.update_layout(map=dict(style="carto-positron", center=dict(lat=40.72, lon=-73.95), zoom=9.4),
                        updatemenus=[dict(type="dropdown", x=0, y=1.12, xanchor="left", active=8, buttons=[
                            dict(label=f"{w}, {h:02d}:00", method="restyle",
                                 args=[{"z": [np.log10(1 + arr[(w, h)])], "customdata": [arr[(w, h)]]}]) for (w, h) in opts])])
        _style(f, "Average pickups per hour by zone (choose day type and hour)", 560, False)
        f.update_layout(margin=dict(l=0, r=0, t=70, b=0))
    else:
        z = df.groupby("zone_id")[Y].mean().sort_values(ascending=False).head(30)
        f = go.Figure(go.Bar(x=[zname.get(i, str(i)) for i in z.index], y=z.values, marker_color=BLUE))
        _style(f, "Zone map unavailable (needs internet on first run): top-30 zones by mean hourly pickups", 460, False)
    figs["map"] = f

    # ---------------- weather
    cov = pd.DataFrame(R["coverage"])
    f = go.Figure()
    f.add_bar(x=[MONTHS[m] for m in cov.month], y=cov.temp * 100, name="Temperature observed", marker_color=BLUE)
    f.add_bar(x=[MONTHS[m] for m in cov.month], y=cov.complete * 100, name="Temperature AND precipitation observed", marker_color=ORANGE)
    _style(f, "Weather data coverage (LaGuardia, NOAA LCDv2): share of hours with a measurement", 360)
    f.update_layout(barmode="group", bargap=.25); f.update_yaxes(title="% of hours", range=[0, 105]); figs["wx_cov"] = f

    def ratio_fig(rows, title, xt):
        f = go.Figure(go.Bar(x=[r["bin"] for r in rows], y=[r["ratio"] for r in rows], marker_color=BLUE,
                             error_y=dict(type="data", symmetric=False, array=[r["hi"] - r["ratio"] for r in rows],
                                          arrayminus=[r["ratio"] - r["lo"] for r in rows]),
                             customdata=[r["n_hours"] for r in rows],
                             hovertemplate="%{x}<br>ratio %{y:.3f}<br>%{customdata:,} hours<extra></extra>"))
        f.add_hline(y=1, line_dash="dot", line_color=MUTED)
        _style(f, title, 360, False); f.update_xaxes(title=xt); f.update_yaxes(title="Demand vs typical (same month, hour, weekday)")
        return f
    figs["wx_temp"] = ratio_fig(R["weather_effects"]["temperature"], "Citywide demand by temperature (ratio to typical; 95% CI)", "Temperature (°C)")
    figs["wx_rain"] = ratio_fig(R["weather_effects"]["precipitation"], "Citywide demand by rainfall (hours with a precipitation reading)", "Precipitation, previous 60 min")

    def pd_fig(key, xt, title):
        runs = R["pd_folds"][key]; f = go.Figure()
        for r, (m, colr) in zip(runs, zip(["Jan", "Apr", "Jul"], [BLUE, ORANGE, AQUA])):
            f.add_scatter(x=r["x"], y=r["y"], name=f"model tested on {m}", line=dict(color=colr, width=2), mode="lines+markers" if key == "precipitation" else "lines")
        _style(f, title, 360); f.update_xaxes(title=xt); f.update_yaxes(title="Avg predicted pickups per zone-hour")
        return f
    figs["wx_pdt"] = pd_fig("temperature", "Temperature (°C)", "Model view: predicted pickups vs temperature (partial dependence)")
    figs["wx_pdp"] = pd_fig("precipitation", "Precipitation (mm, previous 60 min)", "Model view: predicted pickups vs precipitation")

    # ---------------- model performance
    pm = pd.DataFrame(R["P"]["per_month"]); pm = pm[pm.model.isin(["pred_zhd", "pred_adj_P", "pred_lgb_W2"])]
    f = go.Figure()
    for k, colr in (("pred_zhd", ORANGE), ("pred_adj_P", BLUE), ("pred_lgb_W2", GREY)):
        g = pm[pm.model == k]
        f.add_bar(x=[MONTHS[m] for m in g.month], y=g.MAE, name=NAMES[k], marker_color=colr, hovertemplate="%{x}: MAE %{y:.2f}<extra></extra>")
    _style(f, "Error when each month is held out (train on the other months)", 380)
    f.update_layout(barmode="group", bargap=.25); f.update_yaxes(title="MAE (pickups per zone-hour)"); figs["mod_month"] = f

    labs = {"adj_P_vs_zhd": "Baseline + rainfall adjustment", "adj_T_vs_zhd": "Baseline + temperature adjustment",
            "adj_TP_vs_zhd": "Baseline + temp. + rain adjustment", "lgb_W1_vs_W0": "LightGBM: add temperature",
            "lgb_W2_vs_W0": "LightGBM: add temp. + precip.", "glm_W2_vs_W0": "Poisson GLM: add temp. + precip."}
    f = go.Figure()
    for k, lab in labs.items():
        r = wd[k]
        f.add_scatter(x=[r["dMAE"]], y=[lab], mode="markers", marker=dict(size=12, color=BLUE if r["dMAE_ci"][1] < 0 else GREY), showlegend=False,
                      error_x=dict(type="data", symmetric=False, array=[r["dMAE_ci"][1] - r["dMAE"]], arrayminus=[r["dMAE"] - r["dMAE_ci"][0]], color=INK),
                      hovertemplate=f"{lab}<br>change in MAE %{{x:.4f}}<extra></extra>")
    f.add_vline(x=0, line_dash="dot", line_color=MUTED)
    _style(f, "Does weather help? Change in MAE when weather is added (95% CI; below 0 = better)", 380, False)
    f.update_xaxes(title="Change in MAE (pickups per zone-hour)"); figs["mod_wx"] = f

    imp = pd.DataFrame(R["importance"]).sort_values("mean")
    f = go.Figure(go.Bar(y=imp.group, x=imp["mean"], orientation="h", marker_color=[BLUE if g in ("Location (zone)", "Hour of day", "Day of week") else AQUA for g in imp.group],
                         hovertemplate="%{y}<br>MAE rises by %{x:.3f} when shuffled<extra></extra>"))
    _style(f, "Permutation importance (LightGBM + weather, 3 held-out months)", 380, False)
    f.update_xaxes(title="Increase in MAE when the predictor is shuffled"); figs["mod_imp"] = f

    s = P.sample(min(150_000, len(P)), random_state=1); mx = np.log1p(max(s[Y].max(), s.pred_adj_P.max()))
    f = go.Figure(go.Histogram2d(x=np.log1p(s.pred_adj_P), y=np.log1p(s[Y]), nbinsx=55, nbinsy=55, colorscale=SEQ, colorbar=dict(title="cells")))
    f.add_scatter(x=[0, mx], y=[0, mx], mode="lines", line=dict(color=ORANGE, dash="dash"), name="perfect prediction")
    tk = [t for t in (0, 1, 5, 20, 100, 500) if np.log1p(t) <= mx]
    _style(f, "Predicted vs actual pickups per zone-hour (held-out, log scale)", 400)
    f.update_xaxes(title="Predicted", tickvals=np.log1p(tk), ticktext=tk); f.update_yaxes(title="Actual", tickvals=np.log1p(tk), ticktext=tk)
    figs["mod_scatter"] = f

    sh = pd.DataFrame(R["sub"]["hour"])
    f = go.Figure(); f.add_bar(x=sh.hour, y=sh.MAE, name="MAE (model)", marker_color=BLUE)
    f.add_scatter(x=sh.hour, y=sh.mean_pickups, name="Mean pickups", line=dict(color=ORANGE, width=2))
    _style(f, "Error by hour of day vs how busy the hour is", 380); f.update_xaxes(title="Hour of day", dtick=2); figs["mod_hour"] = f

    st = pd.DataFrame(R["sub"]["tier"]).sort_values("tier")
    f = go.Figure(); f.add_bar(x=st.tier, y=st.MAE_base, name="Baseline", marker_color=GREY)
    f.add_bar(x=st.tier, y=st.MAE, name="Baseline x rainfall adjustment", marker_color=BLUE)
    _style(f, "Error by zone volume quartile", 380); f.update_layout(barmode="group", bargap=.25)
    f.update_yaxes(title="MAE (pickups per zone-hour)"); figs["mod_tier"] = f

    # ---------------- zone explorer
    top = df.groupby("zone_id")[Y].sum().sort_values(ascending=False).head(40).index
    pz = wk[wk.zone_id.isin(top)]
    f = go.Figure(); btn = []
    for i, z in enumerate(top):
        g = pz[pz.zone_id == z].sort_values("hour_start_local")
        v = i == 0
        f.add_scatter(x=g.hour_start_local, y=g[Y], name="Actual", line=dict(color=INK, width=2), visible=v, showlegend=v)
        f.add_scatter(x=g.hour_start_local, y=g.pred_adj_P, name="Baseline x rainfall adjustment", line=dict(color=BLUE, width=2), visible=v, showlegend=v)
        f.add_scatter(x=g.hour_start_local, y=g.pred_zhd, name="Baseline", line=dict(color=ORANGE, dash="dot", width=1.5), visible=v, showlegend=v)
        vis = [False] * (3 * len(top)); vis[3 * i:3 * i + 3] = [True] * 3
        btn.append(dict(label=zname.get(z, str(z))[:50], method="update", args=[{"visible": vis}]))
    f.update_layout(updatemenus=[dict(type="dropdown", buttons=btn, x=0, y=1.15, xanchor="left")])
    _style(f, "Zone explorer: held-out week of 14 July 2025", 480); f.update_yaxes(title="Pickups per hour"); figs["zone"] = f

    # ---------------- tables
    def row(k, v):
        ci = lambda key, d: f"[{_f(v[key][0], d)}, {_f(v[key][1], d)}]"
        return (f"<tr><td>{NAMES[k]}</td><td>{_f(v['MAE'])}</td><td class=m>{ci('MAE_ci', 2)}</td><td>{_f(v['RMSE'])}</td>"
                f"<td>{_f(v['R2'], 3)}</td><td class=m>{ci('R2_ci', 3)}</td><td>{_f(v['PoissonDev'], 3)}</td><td>{v['WAPE']*100:.1f}%</td></tr>")
    tbl = ("<table><thead><tr><th>Model</th><th>MAE</th><th>95% CI</th><th>RMSE</th><th>R²</th><th>95% CI</th><th>Poisson dev.</th><th>WAPE</th></tr></thead><tbody>" +
           "".join(row(k, v) for k, v in sorted(mP.items(), key=lambda kv: kv[1]["MAE"])) + "</tbody></table>")
    tm = R["T"]["metrics"]
    tbl_t = ("<table><thead><tr><th>Model (all 4 months, temperature only)</th><th>MAE</th><th>95% CI</th><th>R²</th></tr></thead><tbody>" +
             "".join(f"<tr><td>{NAMES[k]}</td><td>{_f(v['MAE'])}</td><td class=m>[{_f(v['MAE_ci'][0])}, {_f(v['MAE_ci'][1])}]</td><td>{_f(v['R2'],3)}</td></tr>"
                     for k, v in sorted(tm.items(), key=lambda kv: kv[1]["MAE"])) + "</tbody></table>")
    cvr = pd.DataFrame(R["cv_weeks"] or [])
    cvt = "" if cvr.empty else ("<table><thead><tr><th>Random whole-week CV (all months mixed)</th><th>MAE mean ± sd</th><th>R² mean ± sd</th></tr></thead><tbody>" +
           "".join(f"<tr><td>{ {'zhd':'Zone x hour x weekday mean','lgb_W0':'LightGBM (no weather)','lgb_W2':'LightGBM (+ weather)'}[r.model]}</td>"
                   f"<td>{_f(r.MAE_mean)} ± {_f(r.MAE_std)}</td><td>{_f(r.R2_mean,3)} ± {_f(r.R2_std,3)}</td></tr>" for r in cvr.itertuples()) + "</tbody></table>")
    rd = ("<table><thead><tr><th>Held-out hours</th><th>Rows</th><th>Mean pickups</th><th>MAE baseline</th><th>MAE LightGBM no weather</th><th>MAE baseline x rain adj.</th></tr></thead><tbody>" +
          "".join(f"<tr><td>{r['condition']}</td><td>{r['n_rows']:,}</td><td>{_f(r['mean_pickups'])}</td><td>{_f(r['MAE_zhd'])}</td><td>{_f(r['MAE_W0'])}</td><td>{_f(r['MAE_adj'])}</td></tr>" for r in R["P"]["rain_vs_dry"]) + "</tbody></table>")
    wdays = ("<table><thead><tr><th>Date</th><th>Actual pickups</th><th>Predicted</th><th>Error</th></tr></thead><tbody>" +
             "".join(f"<tr><td>{r['date']}</td><td>{r['actual']:,.0f}</td><td>{r['pred']:,.0f}</td><td>{r['pct_err']*100:+.1f}%</td></tr>" for r in R["worst_days"]) + "</tbody></table>")

    # ---------------- text
    cw = R["citywide_hourly"]; gain = 1 - main["MAE"] / base["MAE"]
    dr, dt_, dl = wd["adj_P_vs_zhd"], wd["adj_T_vs_zhd"], wd["lgb_W2_vs_W0"]
    sj = R.get("sens_jfk"); so = R["sens_oct_zero"]
    answer = (f"<div class=answer><b>Answer.</b> Trained on other months and tested on a month the model never saw, location + hour + weekday "
              f"predict hourly pickups per taxi zone with <b>R² = {_f(base['R2'],3)}</b> (typical error {_f(base['MAE'])} pickups per zone-hour) using nothing but "
              f"average demand for each zone x hour x weekday. <b>Weather adds little:</b> adding rainfall {_verdict(dr)} accuracy "
              f"(MAE change {dr['dMAE']:+.3f}, 95% CI {dr['dMAE_ci'][0]:+.3f} to {dr['dMAE_ci'][1]:+.3f}; R² {_f(main['R2'],3)}), "
              f"adding temperature {_verdict(dt_)} it ({dt_['dMAE']:+.3f}, CI {dt_['dMAE_ci'][0]:+.3f} to {dt_['dMAE_ci'][1]:+.3f}), and giving weather to a flexible "
              f"LightGBM model {_verdict(dl)} it ({dl['dMAE']:+.3f}). Rain does raise citywide demand in rainy hours (see Weather tab), "
              f"but rainy hours are rare. Summed across zones, hourly citywide totals have WAPE {cw['baseline']['WAPE']*100:.1f}%.</div>")
    kp = [("Held-out R² (baseline)", _f(base["R2"], 3), "zone x hour x weekday average, no weather"),
          ("Held-out R² (+ rain)", _f(main["R2"], 3), "Jan, Apr, Jul each held out in turn"),
          ("Held-out MAE (+ rain)", _f(main["MAE"]), f"pickups per zone-hour; baseline {_f(base['MAE'])}"),
          ("Rainfall effect on MAE", f"{dr['dMAE']:+.3f}", f"{_verdict(dr)}; CI {dr['dMAE_ci'][0]:+.3f} to {dr['dMAE_ci'][1]:+.3f}"),
          ("Temperature effect on MAE", f"{dt_['dMAE']:+.3f}", f"{_verdict(dt_)}; CI {dt_['dMAE_ci'][0]:+.3f} to {dt_['dMAE_ci'][1]:+.3f}")]
    cvm = {r["model"]: r for r in (R["cv_weeks"] or [])}
    method = f"""
<h3>Question</h3><p>How accurately can pickup location, hour of day, day of week and weather predict hourly rideshare demand in NYC?</p>
<h3>Data</h3><ul>
<li><b>Demand:</b> NYC TLC High-Volume FHV trip records (Uber/Lyft), January, April, July and October 2025: {R['n_rows']:,} zone-hours across {R['n_zones']} taxi zones. Each row = one zone and one local hour; the target is recorded pickups (not requests); unobserved zone-hours are zero-filled.</li>
<li><b>Weather:</b> NOAA Local Climatological Data v2, LaGuardia (USW00014732): temperature (°C) and precipitation in the previous 60 minutes (mm). One station stands in for the whole city. Missing readings are kept as unknown, never zero. October precipitation is {100-R['coverage'][3]['complete']*100:.0f}% blank.</li></ul>
<h3>Method</h3><ul>
<li><b>Validation:</b> leave-one-month-out. Each month is held out in turn; models train on the others, so no test hour is ever near a training hour. Hyper-parameters are tuned on the latest <i>training</i> month (inner validation).</li>
<li><b>Primary comparison</b> uses hours with complete weather (Jan, Apr, Jul held out). A <b>secondary</b> temperature-only comparison covers all four months.</li>
<li><b>Models:</b> global mean, zone mean, zone x hour x weekday mean (strong non-ML baseline), Poisson GLM, LightGBM with Poisson loss (ablation with/without weather), and <b>baseline x weather adjustment</b>: a small Poisson regression that scales the baseline up or down using temperature and/or rainfall, fitted with a leave-one-out baseline so no row leaks into its own baseline. The last design isolates whether weather adds information beyond time and place without letting a flexible model memorise which month it is.</li>
<li><b>Uncertainty:</b> 95% CI from a day-block bootstrap (resample whole calendar days). Robustness: {("random whole-week CV (LightGBM R² %.3f with weather vs %.3f without; baseline %.3f), " % (cvm['lgb_W2']['R2_mean'], cvm['lgb_W0']['R2_mean'], cvm['zhd']['R2_mean'])) if cvm else ""}October blank precipitation treated as dry (LightGBM weather MAE change {so['diff']['dMAE']:+.3f}, CI {so['diff']['dMAE_ci'][0]:+.3f} to {so['diff']['dMAE_ci'][1]:+.3f}), and JFK weather instead of LaGuardia (LightGBM weather MAE change {'%+.3f' % sj['diff']['dMAE'] if sj else 'n/a'}).</li></ul>
<h3>Limitations</h3><ul>
<li>Four sampled months, one year: season and weather are intertwined, and the held-out months differ in level (e.g. Oct has more pickups). Weather effects are associations, not causes.</li>
<li>Precipitation is a trailing 60-minute reading from one airport station; October precipitation is mostly missing, so the precipitation question is answered on Jan/Apr/Jul only. Rain is rare (a few % of hours).</li>
<li>TLC records completed trips, not requests: supply and surge pricing shape the counts. Zero-filling assumes complete reporting.</li>
<li>No holiday or event information: the largest daily errors are listed in the Model performance tab. Observed same-hour weather supports retrospective analysis; real forecasts would need weather forecasts.</li></ul>"""
    css = """
body{margin:0;font-family:Inter,'Segoe UI',Arial,sans-serif;color:#191919;background:#f6f7f9}
header{background:#fff;padding:20px 32px 0;border-bottom:1px solid #e3e5e8}h1{margin:0 0 4px;font-size:22px}.sub{color:#666;font-size:13px;margin-bottom:14px}
nav{display:flex;gap:4px;flex-wrap:wrap}nav button{border:0;background:none;padding:10px 16px;font-size:14px;color:#666;cursor:pointer;border-bottom:3px solid transparent}
nav button.on{color:#257de0;border-color:#257de0;font-weight:600}main{padding:20px 32px;max-width:1300px;margin:auto}.tab{display:none}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin-bottom:18px}
.kpi{background:#fff;border:1px solid #e3e5e8;border-radius:8px;padding:14px 16px}.kpi b{display:block;font-size:26px}.kpi span,.kpi i{font-size:12px;color:#666;font-style:normal;display:block}
.card{background:#fff;border:1px solid #e3e5e8;border-radius:8px;padding:8px;margin-bottom:16px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(480px,1fr));gap:16px}
.answer{background:#fff;border-left:4px solid #257de0;padding:14px 18px;margin-bottom:18px;border-radius:4px;font-size:15px;line-height:1.5}
table{border-collapse:collapse;width:100%;font-size:13px;background:#fff}th,td{padding:7px 10px;border-bottom:1px solid #eceef1;text-align:right}th:first-child,td:first-child{text-align:left}td.m{color:#666}
.txt{background:#fff;border:1px solid #e3e5e8;border-radius:8px;padding:6px 24px 16px;line-height:1.55;font-size:14px}.note{color:#666;font-size:12.5px;margin:6px 4px 14px}
select{font-size:14px;padding:5px 8px;margin-right:10px}.ctl{padding:12px}"""
    card = lambda k: f"<div class=card>{_h(figs[k])}</div>"
    grid = lambda *k: "<div class=grid>" + "".join(card(x) for x in k) + "</div>"
    tcard = lambda t, n="": f"<div class=card style='padding:12px'>{t}<p class=note>{n}</p></div>"
    dry = np.array(R["whatif"]["pred"][R["whatif"]["scenarios"][0]["name"]])
    busiest = int(dry.sum(axis=(1, 2)).argmax())
    zopts = "".join(f"<option value={i}{' selected' if i == busiest else ''}>{zname.get(z, z)}</option>" for i, z in enumerate(R["whatif"]["zones"]))
    dopts = "".join(f"<option value={i}>{d}</option>" for i, d in enumerate(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]))
    body = f"""
<div class=tab id=t1 style=display:block>{answer}<div class=kpis>{''.join(f'<div class=kpi><span>{a}</span><b>{b}</b><i>{c}</i></div>' for a,b,c in kp)}</div>{grid('ov_models','ov_week')}</div>
<div class=tab id=t2>{grid('pat_heat','pat_daily','pat_borough','pat_top')}</div>
<div class=tab id=t3>{card('map')}<p class=note>Colour is log-scaled so quiet zones stay visible. Use the dropdown to step through hours.</p></div>
<div class=tab id=t4><p class=note>Coverage matters: October precipitation is mostly blank, so precipitation results use January, April and July. Ratios compare each hour with the typical level for the same month, hour and weekday, which removes the daily cycle and month-level shifts; they remain associations.</p>{grid('wx_cov','wx_temp','wx_rain','wx_pdt','wx_pdp')}</div>
<div class=tab id=t5>{tcard(tbl, f"Primary comparison: Jan, Apr, Jul each held out in turn ({R['P']['n_test']:,} zone-hours). MAE/RMSE in pickups per zone-hour; WAPE = total absolute error / total pickups. CI = day-block bootstrap.")}
{card('mod_wx')}{grid('mod_month','mod_imp','mod_scatter','mod_hour','mod_tier')}
{tcard(rd, 'Rainy hours are rare, so errors there are noisy.')}{tcard(tbl_t, 'Secondary: all four months held out in turn; temperature is the only weather variable (precipitation unavailable in October).')}
{tcard(cvt, 'Random whole-week CV mixes months in training, so it is easier than holding out a month; it is a robustness check, not the headline.') if cvt else ''}
{tcard(wdays, 'Largest citywide daily errors in held-out months; check these dates for holidays and storms.')}</div>
<div class=tab id=t6>{card('zone')}</div>
<div class=tab id=t7><div class='card ctl'><b>What-if:</b> predicted pickups by hour from the baseline x rainfall-adjusted model, for four rainfall levels (trained on all complete-weather hours).<br><br>
Zone <select id=wz onchange=wf()>{zopts}</select>Weekday <select id=wd onchange=wf()>{dopts}</select><div id=wfp style='height:430px'></div>
<p class=note>Scenarios hold rainfall fixed for all 24 hours. They show associations learned from 3 sampled months (and rain is rare in them), not guaranteed outcomes. Temperature is not in this model because it did not improve held-out accuracy.</p></div></div>
<div class=tab id=t8><div class=txt>{method}</div></div>"""
    tabs = ["Overview", "Demand patterns", "Map", "Weather", "Model performance", "Zone explorer", "What-if", "Method & limits"]
    nav = "".join(f"<button class='{'on' if i == 0 else ''}' onclick='show({i+1})'>{t}</button>" for i, t in enumerate(tabs))
    wi = json.dumps(R["whatif"], separators=(",", ":"))
    js = """
const WI=%s;
function wf(){const z=+document.getElementById('wz').value,d=+document.getElementById('wd').value;
const cols=['#191919','#257de0','#f47230','#00b894'];
const tr=WI.scenarios.map((s,i)=>({x:[...Array(24).keys()],y:WI.pred[s.name][z][d],mode:'lines',name:s.name,line:{color:cols[i],width:i==0?3:2}}));
Plotly.react('wfp',tr,{xaxis:{title:'Hour of day',dtick:2,gridcolor:'#eceef1'},yaxis:{title:'Predicted pickups per hour',gridcolor:'#eceef1'},margin:{l:60,r:20,t:20,b:90},legend:{orientation:'h',y:-0.25},template:'simple_white'},{displaylogo:false,responsive:true});}
function show(n){document.querySelectorAll('.tab').forEach((t,i)=>t.style.display=i+1==n?'block':'none');
document.querySelectorAll('nav button').forEach((b,i)=>b.className=i+1==n?'on':'');
setTimeout(()=>{document.querySelectorAll('#t'+n+' .js-plotly-plot').forEach(p=>Plotly.Plots.resize(p));if(n==7)wf();},30);}""" % wi
    html = f"""<!doctype html><html lang=en><head><meta charset=utf-8><title>NYC rideshare demand dashboard</title>
<meta name=viewport content="width=device-width,initial-scale=1"><style>{css}</style><script>{get_plotlyjs()}</script></head><body>
<header><h1>NYC hourly rideshare demand: location, time and weather</h1>
<div class=sub>DS 3001 · Team 1 · TLC HVFHV (Uber/Lyft) pickups per taxi zone-hour, Jan/Apr/Jul/Oct 2025 · NOAA LCDv2 weather (LaGuardia)</div><nav>{nav}</nav></header>
<main>{body}</main><script>{js}</script></body></html>"""
    out = root / "dashboard"; out.mkdir(exist_ok=True)
    (out / "index.html").write_text(html, encoding="utf-8")
    return out / "index.html"

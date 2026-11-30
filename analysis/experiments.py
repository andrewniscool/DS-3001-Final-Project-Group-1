"""Runs every experiment reported in the notebook, report and dashboard."""
import json
import pickle
import time
from pathlib import Path
import numpy as np
import pandas as pd
from . import modeling as M

Y = M.Y
SCEN = None  # filled in run_all (depends on data quantiles)


def _fmt_pred_cols(res):
    return [c for c in res.columns if c.startswith("pred_")]


def summarize(res, ref="pred_zhd", n_boot=1000):
    """Pooled held-out metrics + day-block bootstrap CIs for every prediction column."""
    cols = _fmt_pred_cols(res)
    ci, diffs = M.bootstrap(res, cols, ref, n_boot)
    out = {}
    for c in cols:
        out[c] = {**M.metrics(res[Y].values, res[c].values), **ci[c]}
    return out, diffs


def per_month(res):
    rows = []
    for m, g in res.groupby("month"):
        for c in _fmt_pred_cols(g):
            rows.append({"month": m, "model": c, **M.metrics(g[Y].values, g[c].values)})
    return pd.DataFrame(rows)


def run_all(root, log=print, jfk=True, cv=True, n_boot=1000, cache=True, zone_subset=None):
    """cache=True stores each expensive stage in results/cache/ (delete the folder to recompute from scratch).
    zone_subset: use only the first N zones (fast smoke test of every code path)."""
    t_all = time.time()
    R = {}
    cdir = Path(root) / "results" / ("cache_smoke" if zone_subset else "cache")

    def stage(name, fn):
        f = cdir / f"{name}.pkl"
        if cache and f.exists():
            log(f"  [cache] {name}")
            return pickle.load(open(f, "rb"))
        out = fn()
        if cache:
            cdir.mkdir(parents=True, exist_ok=True); pickle.dump(out, open(f, "wb"))
        return out

    df = M.load_panel(root, "LGA")
    if zone_subset:
        keep = sorted(df.zone_id.unique())[:zone_subset]; df = df[df.zone_id.isin(keep)].reset_index(drop=True)
    zones = sorted(df.zone_id.unique().tolist())
    lookup = pd.read_csv(root / "data/reference/taxi_zone_lookup.csv").rename(
        columns={"LocationID": "zone_id", "Borough": "borough", "Zone": "zone_name"})
    R["zones"] = lookup[["zone_id", "borough", "zone_name"]].to_dict("records")

    # ---- coverage
    hrs = df.drop_duplicates("hour_start_utc")
    cov = hrs.groupby("month").agg(hours=("hour_start_utc", "size"), temp=("temp_ok", "mean"),
                                   complete=("complete", "mean"), rain_hours=("precip_mm", lambda s: int((s > 0).sum())))
    R["coverage"] = cov.reset_index().to_dict("records")
    octh = hrs[(hrs.month == "2025-10") & hrs.precip_mm.notna()]
    R["oct_available_precip_share_positive"] = float((octh.precip_mm > 0).mean())
    R["n_rows"] = int(len(df)); R["n_zones"] = len(zones)
    P = df[df.complete]
    T = df[df.temp_ok]

    # ---- PRIMARY: complete-weather rows, leave-one-month-out on Jan/Apr/Jul
    def primary():
        log("Set P (complete weather rows): leave-one-month-out")
        resP, infoP, modelsP = M.lomo(P, "P", ["W0", "W1", "W2"], ["W0", "W2"],
                                      ["2025-01", "2025-04", "2025-07"], "W2", zones, log, keep_models=True)
        M.add_adjusted(P, resP, ["T", "P", "TP"])
        # interpretation from the fold models (full-weather LightGBM)
        log("Permutation importance and partial dependence")
        groups = {"Location (zone)": ["zone_id"], "Hour of day": ["hour"], "Day of week": ["day_of_week"],
                  "Temperature": ["temperature_c"], "Precipitation": ["precip_mm"], "Weather (both)": ["temperature_c", "precip_mm"]}
        imps, pdt, pdp = [], [], []
        for m in ["2025-01", "2025-04", "2025-07"]:
            b = modelsP[(m, "W2")]; te = P[P.month == m]
            f = lambda x, b=b: M.lgb_predict(b, x, M.W2, zones)
            imps.append(pd.DataFrame(M.permutation_importance(f, te, groups)).set_index("group").dMAE)
            pdt.append(M.partial_dependence(f, te, "temperature_c", n_grid=20))
            pdp.append(M.partial_dependence(f, te, "precip_mm", n_grid=12))
        imp = pd.concat(imps, axis=1); imp.columns = ["Jan", "Apr", "Jul"]; imp["mean"] = imp.mean(axis=1)
        return resP, infoP, imp.reset_index().to_dict("records"), {"temperature": pdt, "precipitation": pdp}
    resP, infoP, R["importance"], R["pd_folds"] = stage("primary", primary)

    mP, dP = summarize(resP, n_boot=n_boot)
    R["P"] = {"metrics": mP, "vs_baseline": dP, "folds": infoP, "per_month": per_month(resP).to_dict("records"),
              "n_test": int(len(resP)),
              "weather_diffs": {
                  "lgb_W1_vs_W0": M.paired_diff(resP, "pred_lgb_W1", "pred_lgb_W0", n_boot),
                  "lgb_W2_vs_W0": M.paired_diff(resP, "pred_lgb_W2", "pred_lgb_W0", n_boot),
                  "lgb_W2_vs_W1": M.paired_diff(resP, "pred_lgb_W2", "pred_lgb_W1", n_boot),
                  "glm_W2_vs_W0": M.paired_diff(resP, "pred_glm_W2", "pred_glm_W0", n_boot),
                  "lgb_W2_vs_zhd": M.paired_diff(resP, "pred_lgb_W2", "pred_zhd", n_boot),
                  "adj_T_vs_zhd": M.paired_diff(resP, "pred_adj_T", "pred_zhd", n_boot),
                  "adj_P_vs_zhd": M.paired_diff(resP, "pred_adj_P", "pred_zhd", n_boot),
                  "adj_TP_vs_zhd": M.paired_diff(resP, "pred_adj_TP", "pred_zhd", n_boot)}}
    rain = resP.precip_mm > 0
    R["P"]["rain_vs_dry"] = [{"condition": lab, "n_rows": int(mask.sum()),
                              "MAE_W0": float(np.abs(resP[Y] - resP.pred_lgb_W0)[mask].mean()),
                              "MAE_W2": float(np.abs(resP[Y] - resP.pred_lgb_W2)[mask].mean()),
                              "MAE_zhd": float(np.abs(resP[Y] - resP.pred_zhd)[mask].mean()),
                              "MAE_adj": float(np.abs(resP[Y] - resP.pred_adj_P)[mask].mean()),
                              "mean_pickups": float(resP[Y][mask].mean())}
                             for lab, mask in (("dry hours", ~rain), ("rainy hours (>0 mm)", rain))]

    # ---- SECONDARY: temperature-only on all temperature-available rows, all 4 months
    def secondary():
        log("Set T (temperature available): leave-one-month-out, all 4 months")
        r, i = M.lomo(T, "T", ["W0", "W1"], [], sorted(T.month.unique()), "W1", zones, log)
        M.add_adjusted(T, r, ["T"])
        return r, i
    resT, infoT = stage("secondary", secondary)
    mT, dT = summarize(resT, n_boot=n_boot)
    R["T"] = {"metrics": mT, "vs_baseline": dT, "folds": infoT, "per_month": per_month(resT).to_dict("records"),
              "n_test": int(len(resT)),
              "temp_diff": M.paired_diff(resT, "pred_lgb_W1", "pred_lgb_W0", n_boot),
              "adj_T_vs_zhd": M.paired_diff(resT, "pred_adj_T", "pred_zhd", n_boot),
              "adj_by_month": {m: M.paired_diff(g, "pred_adj_T", "pred_zhd", n_boot) for m, g in resT.groupby("month")},
              "temp_diff_by_month": {m: M.paired_diff(g, "pred_lgb_W1", "pred_lgb_W0", n_boot) for m, g in resT.groupby("month")}}

    # ---- SENSITIVITY 1: October blank precipitation assumed dry (explicit assumption, NOT the main result)
    def oct_zero():
        log("Sensitivity: October blank precipitation treated as 0")
        d2 = df[df.temp_ok].copy()
        o = d2.month == "2025-10"
        d2.loc[o, "precip_mm"] = d2.loc[o, "precip_mm"].fillna(0.0)
        d2["complete"] = d2.temperature_c.notna() & d2.precip_mm.notna()
        r, _ = M.lomo(d2[d2.complete], "O", ["W0", "W2"], [], ["2025-10"], "W2", zones, log)
        return r
    resO = stage("oct_zero", oct_zero)
    R["sens_oct_zero"] = {"W0_MAE": M.metrics(resO[Y], resO.pred_lgb_W0)["MAE"], "W2_MAE": M.metrics(resO[Y], resO.pred_lgb_W2)["MAE"],
                          "diff": M.paired_diff(resO, "pred_lgb_W2", "pred_lgb_W0", n_boot)}

    # ---- SENSITIVITY 2: JFK weather station instead of LaGuardia
    if jfk:
        def jfk_run():
            log("Sensitivity: JFK weather station")
            dj = M.load_panel(root, "JFK")
            if zone_subset:
                dj = dj[dj.zone_id.isin(zones)]
            Pj = dj[dj.complete]
            months_j = [m for m in ["2025-01", "2025-04", "2025-07"] if (Pj.month == m).sum() > 0]
            r, _ = M.lomo(Pj, "J", ["W0", "W2"], [], months_j, "W2", zones, log)
            return r, months_j
        resJ, months_j = stage("jfk", jfk_run)
        R["sens_jfk"] = {"months": months_j, "n_test": int(len(resJ)),
                         "W0_MAE": M.metrics(resJ[Y], resJ.pred_lgb_W0)["MAE"], "W2_MAE": M.metrics(resJ[Y], resJ.pred_lgb_W2)["MAE"],
                         "diff": M.paired_diff(resJ, "pred_lgb_W2", "pred_lgb_W0", n_boot)}

    # ---- robustness: random whole-week blocked CV (interpolation within seasons)
    prm = pd.DataFrame([f["params"] for f in infoP]).mode().iloc[0].to_dict()
    prm = {k: (int(v) if k in ("num_leaves", "min_data_in_leaf") else float(v)) for k, v in prm.items()}
    rounds = {s_: int(np.median([f["rounds"][s_] for f in infoP])) for s_ in ("W0", "W1", "W2")}
    R["cv_weeks"] = None
    if cv:
        def cv_run():
            log("Blocked weekly CV (secondary)")
            return M.blocked_week_cv(P, ["W0", "W2"], prm, rounds, zones)
        cvdf = stage("cv_weeks", cv_run)
        R["cv_weeks"] = cvdf.groupby("model")[["MAE", "RMSE", "R2", "PoissonDev"]].agg(["mean", "std"]).pipe(
            lambda x: x.set_axis([f"{a}_{b}" for a, b in x.columns], axis=1)).reset_index().to_dict("records")

    # ---- subgroup diagnostics (primary set, main model = baseline x rainfall adjustment)
    zvol = P.groupby("zone_id")[Y].mean()
    tier = pd.qcut(zvol, 4, labels=["Q1 (quietest)", "Q2", "Q3", "Q4 (busiest)"])
    d = resP.merge(lookup[["zone_id", "borough"]], on="zone_id", how="left")
    d["tier"] = d.zone_id.map(tier).astype(str)
    d["ae_w2"] = (d[Y] - d.pred_adj_P).abs()
    d["ae_w0"] = (d[Y] - d.pred_lgb_W0).abs()
    d["ae_zhd"] = (d[Y] - d.pred_zhd).abs()
    agg = dict(MAE=("ae_w2", "mean"), MAE_W0=("ae_w0", "mean"), MAE_base=("ae_zhd", "mean"), mean_pickups=(Y, "mean"), n=(Y, "size"))
    R["sub"] = {k: d.groupby(k).agg(**agg).reset_index().to_dict("records") for k in ("hour", "borough", "tier", "month")}
    cityd = d.groupby("date").agg(actual=(Y, "sum"), pred=("pred_adj_P", "sum"), base=("pred_zhd", "sum")).reset_index()
    cityd["pct_err"] = (cityd.pred - cityd.actual) / cityd.actual
    cityd["date"] = cityd.date.dt.strftime("%Y-%m-%d")
    R["worst_days"] = cityd.reindex(cityd.pct_err.abs().sort_values(ascending=False).index).head(8).to_dict("records")
    ch = d.groupby("hour_start_local").agg(y=(Y, "sum"), p=("pred_adj_P", "sum"), b=("pred_zhd", "sum"))
    R["citywide_hourly"] = {"model": M.metrics(ch.y, ch.p), "baseline": M.metrics(ch.y, ch.b), "mean_total": float(ch.y.mean())}

    # ---- descriptive weather association
    R["weather_effects"] = M.weather_effects(df)

    # ---- final rainfall-adjusted model on all complete rows -> what-if scenarios for the dashboard
    log("Final model + what-if scenarios")
    levels = [("Dry", 0.0), ("Light rain (0.5 mm)", 0.5), ("Moderate rain (1.5 mm)", 1.5), ("Heavy rain (3 mm)", 3.0)]
    whatif = M.final_adjusted_scenarios(P, zones, levels)
    R["whatif"] = {"scenarios": [{"name": n, "temp": None, "precip": p_} for n, p_ in levels], "zones": zones,
                   "pred": {n: np.round(v, 1).tolist() for n, v in whatif.items()}}
    R["final_params"] = prm; R["final_rounds"] = rounds
    R["elapsed_sec"] = round(time.time() - t_all, 1)
    return R, {"P": resP, "T": resT, "df": df}

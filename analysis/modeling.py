"""Modeling and evaluation for hourly NYC rideshare demand.

Target: pickup_count per taxi zone per hour (recorded Uber + Lyft pickups).
Predictors: zone, hour of day, day of week, weather (temperature, precipitation).
Validation: leave-one-month-out (train on other months, test on the held-out month).
"""
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import PoissonRegressor
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
Y = "pickup_count"
W0 = ["zone_id", "hour", "day_of_week"]                    # location + time only
W1 = W0 + ["temperature_c"]                                # + temperature
W2 = W1 + ["precip_mm"]                                    # + precipitation (full weather)
FEATURE_SETS = {"W0": W0, "W1": W1, "W2": W2}
LABEL = {"W0": "Location + time (no weather)", "W1": "+ temperature", "W2": "+ temperature + precipitation"}

PARAM_GRID = [
    dict(num_leaves=15, learning_rate=0.1, min_data_in_leaf=500, lambda_l2=0.0),
    dict(num_leaves=31, learning_rate=0.1, min_data_in_leaf=200, lambda_l2=1.0),
    dict(num_leaves=63, learning_rate=0.1, min_data_in_leaf=200, lambda_l2=10.0),
    dict(num_leaves=127, learning_rate=0.05, min_data_in_leaf=500, lambda_l2=10.0),
]


# ----------------------------------------------------------------------------- data
def load_panel(root, station="LGA"):
    """Hourly zone panel with weather joined (team's committed processed files)."""
    d = root / "data" / "processed"
    suffix = "" if station == "LGA" else f"{station}_"
    frames = [pd.read_parquet(p) for p in sorted(d.glob(f"demand_weather_{suffix}2025-??.parquet"))]
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={"precip_previous_60min_mm": "precip_mm"})
    for c in ("temperature_c", "precip_mm"):
        df[c] = df[c].astype("float64")                    # nullable Float64 -> float64 with NaN = unknown
    df["zone_id"] = df.zone_id.astype("int32")
    df["hour"] = df.hour_start_local.dt.hour.astype("int8")
    df["date"] = df.hour_start_local.dt.normalize()
    df["month"] = df.hour_start_local.dt.strftime("%Y-%m")
    df["block"] = ((df.date - df.date.min()).dt.days // 7).astype("int16")   # calendar week id
    df["temp_ok"] = df.temperature_c.notna()
    df["complete"] = df.temperature_c.notna() & df.precip_mm.notna()
    return df.sort_values(["hour_start_utc", "zone_id"]).reset_index(drop=True)


# ----------------------------------------------------------------------------- metrics
def poisson_dev(y, p):
    p = np.clip(np.asarray(p, float), 1e-6, None); y = np.asarray(y, float)
    t = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / p), 0.0)
    return float(np.mean(2 * (t - (y - p))))


def metrics(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float); e = y - p
    return {"MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
            "R2": float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            "PoissonDev": poisson_dev(y, p), "WAPE": float(np.abs(e).sum() / y.sum())}


# ----------------------------------------------------------------------------- baselines
def baselines(train, test):
    gm = train[Y].mean()
    zm = train.groupby("zone_id")[Y].mean()
    zone = test.zone_id.map(zm).fillna(gm).values
    t = train.groupby(["zone_id", "hour", "day_of_week"])[Y].mean().rename("m").reset_index()
    zhd = test[["zone_id", "hour", "day_of_week"]].merge(t, how="left", on=["zone_id", "hour", "day_of_week"]).m.values
    zhd = np.where(np.isnan(zhd), zone, zhd)
    return {"global": np.full(len(test), gm), "zone": zone, "zhd": zhd}


# ----------------------------------------------------------------------------- Poisson GLM
def glm_fit_predict(train, test, feats):
    cat = [c for c in ("zone_id", "hour", "day_of_week") if c in feats]
    num = [c for c in feats if c not in cat]
    ct = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), cat), ("n", StandardScaler(), num)])
    prep = lambda d: d[feats].astype({c: str for c in cat})
    m = make_pipeline(ct, PoissonRegressor(alpha=1e-5, max_iter=300))
    m.fit(prep(train), train[Y].values)
    return m.predict(prep(test))


# ----------------------------------------------------------------------------- LightGBM
def _X(df, feats, zones):
    X = df[feats].copy()
    X["zone_id"] = pd.Categorical(X.zone_id, categories=zones)
    return X


MAX_ROUNDS = 1000


def lgb_fit(train, feats, zones, params, rounds=None, val=None, max_rounds=None):
    max_rounds = max_rounds or MAX_ROUNDS
    p = dict(objective="poisson", verbose=-1, seed=SEED, cat_smooth=20, num_threads=0, feature_pre_filter=False)
    p.update(params)
    dtr = lgb.Dataset(_X(train, feats, zones), train[Y].values)
    if val is not None:
        dva = lgb.Dataset(_X(val, feats, zones), val[Y].values, reference=dtr)
        b = lgb.train(p, dtr, max_rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(40, verbose=False)])
        return b, int(b.best_iteration)
    return lgb.train(p, dtr, rounds), rounds


def lgb_predict(b, df, feats, zones):
    return b.predict(_X(df, feats, zones))


def inner_split(train):
    """Inner validation = latest training month with at least 300 hours (chronological, no leakage)."""
    hrs = train.groupby("month").hour_start_utc.nunique()
    vm = [m for m in sorted(hrs.index) if hrs[m] >= 300][-1]
    return train[train.month != vm], train[train.month == vm], vm


def tune(tr, va, feats, zones):
    rows = []
    for prm in PARAM_GRID:
        b, it = lgb_fit(tr, feats, zones, prm, val=va)
        rows.append({**prm, "best_iter": it, "val_dev": poisson_dev(va[Y].values, lgb_predict(b, va, feats, zones))})
    t = pd.DataFrame(rows)
    best = t.loc[t.val_dev.idxmin()]
    prm = {k: (int(best[k]) if k in ("num_leaves", "min_data_in_leaf") else float(best[k]))
           for k in ("num_leaves", "learning_rate", "min_data_in_leaf", "lambda_l2")}
    return prm, t


# ----------------------------------------------------------------------------- leave-one-month-out
def lomo(df, name, lgb_sets, glm_sets, test_months, tune_set, zones, log=print, keep_models=False):
    """For each test month: train on all other months of `df`, tune on an inner month, predict test month."""
    out, info, models = [], [], {}
    for m in test_months:
        t0 = time.time()
        test = df[df.month == m]
        train = df[df.month != m]
        tr_in, va_in, vm = inner_split(train)
        prm, tune_tbl = tune(tr_in, va_in, FEATURE_SETS[tune_set], zones)
        p = baselines(train, test)
        preds = {"pred_global": p["global"], "pred_zone": p["zone"], "pred_zhd": p["zhd"]}
        rounds = {}
        for s in lgb_sets:
            _, it = lgb_fit(tr_in, FEATURE_SETS[s], zones, prm, val=va_in)
            rounds[s] = max(50, int(it * 1.1))
            b, _ = lgb_fit(train, FEATURE_SETS[s], zones, prm, rounds=rounds[s])
            preds[f"pred_lgb_{s}"] = lgb_predict(b, test, FEATURE_SETS[s], zones)
            if keep_models:
                models[(m, s)] = b
        for s in glm_sets:
            preds[f"pred_glm_{s}"] = glm_fit_predict(train, test, FEATURE_SETS[s])
        keep = test[["zone_id", "hour_start_local", "date", "month", "hour", "day_of_week", "block",
                     "temperature_c", "precip_mm", Y]].copy()
        for k, v in preds.items():
            keep[k] = v
        out.append(keep)
        info.append({"test_month": m, "inner_val_month": vm, "params": prm, "rounds": rounds,
                     "n_train": len(train), "n_test": len(test), "sec": round(time.time() - t0, 1)})
        log(f"  fold {m}: train={len(train):,} test={len(test):,} params={prm} rounds={rounds} ({time.time()-t0:.0f}s)")
    res = pd.concat(out, ignore_index=True)
    return (res, info, models) if keep_models else (res, info)


def blocked_week_cv(df, lgb_sets, params, rounds, zones, n_splits=5):
    """Secondary check: hold out whole calendar weeks (random), all months mixed."""
    out = []
    for f, (itr, ite) in enumerate(GroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED).split(df, groups=df.block)):
        tr, te = df.iloc[itr], df.iloc[ite]
        row = {"zhd": baselines(tr, te)["zhd"]}
        for s in lgb_sets:
            b, _ = lgb_fit(tr, FEATURE_SETS[s], zones, params, rounds=rounds[s])
            row[f"lgb_{s}"] = lgb_predict(b, te, FEATURE_SETS[s], zones)
        for k, p in row.items():
            out.append({"fold": f, "model": k, **metrics(te[Y].values, p)})
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------- uncertainty
def bootstrap(res, pred_cols, ref, n_boot=1000, seed=SEED):
    """Day-block bootstrap: resample whole calendar days (hours/zones within a day are dependent)."""
    y = res[Y].values.astype(float)
    base = pd.DataFrame({"date": res.date.values, "y": y, "y2": y ** 2}).groupby("date").agg(
        sy=("y", "sum"), sy2=("y2", "sum"), n=("y", "size"))
    comp = {}
    for c in pred_cols:
        e = y - res[c].values
        g = pd.DataFrame({"date": res.date.values, "a": np.abs(e), "s": e ** 2}).groupby("date").agg(sa=("a", "sum"), ss=("s", "sum"))
        comp[c] = g.join(base).sort_index()
    nd = len(base)
    idx = np.random.default_rng(seed).integers(0, nd, (n_boot, nd))
    ci, mae_b = {}, {}
    for c, g in comp.items():
        a, s, sy, sy2, n = (g[k].values[idx].sum(1) for k in ("sa", "ss", "sy", "sy2", "n"))
        mae_b[c] = a / n
        q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        ci[c] = {"MAE_ci": q(a / n), "RMSE_ci": q(np.sqrt(s / n)), "R2_ci": q(1 - s / (sy2 - sy ** 2 / n))}
    diffs = {}
    for c in pred_cols:
        if c != ref:
            d = mae_b[c] - mae_b[ref]
            diffs[c] = {"ref": ref, "dMAE": float(d.mean()), "dMAE_ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    return ci, diffs


def paired_diff(res, a, b, n_boot=1000):
    """Bootstrap CI for MAE(a) - MAE(b) on the same rows (negative = a better)."""
    _, d = bootstrap(res, [a, b], b, n_boot)
    return d[a]


# ----------------------------------------------------------------------------- interpretation
def permutation_importance(predict_fn, df, groups, n=150_000, repeats=3, seed=SEED):
    rng = np.random.default_rng(seed)
    s = df.sample(min(n, len(df)), random_state=seed).reset_index(drop=True)
    base = metrics(s[Y].values, predict_fn(s))
    rows = []
    for g, cols in groups.items():
        d = []
        for _ in range(repeats):
            s2 = s.copy(); s2[cols] = s[cols].values[rng.permutation(len(s))]
            d.append(metrics(s[Y].values, predict_fn(s2))["MAE"] - base["MAE"])
        rows.append({"group": g, "dMAE": float(np.mean(d)), "dMAE_sd": float(np.std(d))})
    return rows


def partial_dependence(predict_fn, df, feature, n_rows=40_000, n_grid=25, seed=SEED):
    s = df.sample(min(n_rows, len(df)), random_state=seed).reset_index(drop=True)
    grid = np.unique(np.quantile(df[feature].dropna(), np.linspace(0.02, 0.98, n_grid)))
    ys = []
    for v in grid:
        s2 = s.copy(); s2[feature] = v
        ys.append(float(predict_fn(s2).mean()))
    return {"x": grid.tolist(), "y": ys}


def weather_effects(df, n_boot=500, seed=SEED):
    """Descriptive association: citywide pickups relative to the typical level for the same month,
    hour of day and weekday (removes the daily cycle AND month-to-month level shifts)."""
    c = (df.groupby("hour_start_utc").agg(total=(Y, "sum"), temp=("temperature_c", "first"),
         precip=("precip_mm", "first"), hour=("hour", "first"), dow=("day_of_week", "first"),
         month=("month", "first"), date=("date", "first")).reset_index())
    c["ratio"] = c.total / c.groupby(["month", "hour", "dow"]).total.transform("mean")
    rng = np.random.default_rng(seed)
    days = np.sort(c.date.unique())

    def summ(col, order):
        rows = []
        for lab in order:
            sub = c[c[col] == lab]
            if len(sub) < 15:
                continue
            g = sub.groupby("date").ratio.agg(["sum", "count"]).reindex(days).fillna(0)
            idx = rng.integers(0, len(days), (n_boot, len(days)))
            bs = g["sum"].values[idx].sum(1) / np.maximum(g["count"].values[idx].sum(1), 1)
            rows.append({"bin": lab, "n_hours": int(len(sub)), "ratio": float(sub.ratio.mean()),
                         "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5))})
        return rows
    tb = [-30, 0, 5, 10, 15, 20, 25, 30, 50]
    tl = [f"{a} to {b}" for a, b in zip(tb[:-1], tb[1:])]
    c["tbin"] = pd.cut(c.temp, tb, labels=tl).astype(object)
    pl = ["dry (0)", "light (0-1 mm)", "moderate (1-2.5 mm)", "heavy (>2.5 mm)"]
    c["pbin"] = pd.cut(c.precip, [-1, 0, 1, 2.5, 500], labels=pl).astype(object)
    c.loc[c.precip.isna(), "pbin"] = None
    return {"temperature": summ("tbin", tl), "precipitation": summ("pbin", pl)}


# ----------------------------------------------------------------------------- weather adjustment of the baseline
def _wx_design(df, variant, mu_sd):
    cols = []
    if variant in ("T", "TP"):
        t = (df.temperature_c.values - mu_sd[0]) / mu_sd[1]
        cols += [t, t ** 2]
    if variant in ("P", "TP"):
        p = df.precip_mm.values
        cols += [(p > 0).astype(float), np.minimum(p, 5.0)]
    return np.column_stack(cols)


def add_adjusted(full, res, variants, train_filter=None):
    """Low-variance weather test: pred = baseline(zone x hour x weekday) x exp(weather adjustment).

    The adjustment is a small Poisson regression on the ratio y / baseline (equivalent to a log-offset
    model). Training rows use a leave-one-out baseline so a row's own value never leaks into its
    baseline. Fitted separately for each held-out month (trained only on the other months)."""
    for v in variants:
        res["pred_adj_" + v] = np.nan
    for m in res.month.unique():
        train = full[full.month != m]
        if train_filter is not None:
            train = train[train_filter(train)]
        key = ["zone_id", "hour", "day_of_week"]
        g = train.groupby(key)[Y]
        s, n = g.transform("sum"), g.transform("count")
        zone_mean = train.groupby("zone_id")[Y].transform("mean")
        loo = np.where(n > 1, (s - train[Y]) / (n - 1).clip(lower=1), zone_mean)
        base = np.clip(loo, 0.1, None)
        mu_sd = (train.temperature_c.mean(), train.temperature_c.std())
        idx = res.month == m
        for v in variants:
            model = make_pipeline(StandardScaler(), PoissonRegressor(alpha=1e-6, max_iter=300))
            model.fit(_wx_design(train, v, mu_sd), train[Y].values / base, poissonregressor__sample_weight=base)
            mult = model.predict(_wx_design(res[idx], v, mu_sd))
            res.loc[idx, "pred_adj_" + v] = res.loc[idx, "pred_zhd"].values * mult
    return res


def final_adjusted_scenarios(full, zones, precip_levels):
    """Final rainfall-adjusted model fitted on all complete-weather rows -> hourly predictions per zone/weekday
    for each rainfall level (for the dashboard what-if tool)."""
    key = ["zone_id", "hour", "day_of_week"]
    g = full.groupby(key)[Y]
    s, n = g.transform("sum"), g.transform("count")
    zmean = full.groupby("zone_id")[Y].transform("mean")
    base = np.clip(np.where(n > 1, (s - full[Y]) / (n - 1).clip(lower=1), zmean), 0.1, None)
    mu_sd = (full.temperature_c.mean(), full.temperature_c.std())
    model = make_pipeline(StandardScaler(), PoissonRegressor(alpha=1e-6, max_iter=300))
    model.fit(_wx_design(full, "P", mu_sd), full[Y].values / base, poissonregressor__sample_weight=base)
    cells = full.groupby(key)[Y].mean()
    idx = pd.MultiIndex.from_product([zones, range(7), range(24)], names=["zone_id", "day_of_week", "hour"])
    cells = cells.reorder_levels(["zone_id", "day_of_week", "hour"]).reindex(idx)
    zm = full.groupby("zone_id")[Y].mean()
    cells = cells.fillna(pd.Series(cells.index.get_level_values(0).map(zm), index=cells.index))
    out = {}
    for name, p in precip_levels:
        mult = float(model.predict(_wx_design(pd.DataFrame({"precip_mm": [p]}), "P", mu_sd))[0])
        out[name] = (cells.values * mult).reshape(len(zones), 7, 24)
    return out

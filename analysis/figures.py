"""Static, labeled figures for the notebook and report (saved as PNG)."""
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from .dashboard import NAMES, MONTHS

BLUE, ORANGE, AQUA, GREY, INK = "#257de0", "#f47230", "#00b894", "#b7bcc4", "#191919"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})


def _save(fig, out, name):
    fig.tight_layout(); fig.savefig(out / name, dpi=200, facecolor="white"); plt.close(fig)


def save_all(R, D, out):
    out.mkdir(parents=True, exist_ok=True)
    mP = R["P"]["metrics"]; Y = "pickup_count"

    # 1. model comparison
    order = sorted(mP, key=lambda k: -mP[k]["MAE"])
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    ax.barh([NAMES[k] for k in order], [mP[k]["MAE"] for k in order],
            color=[BLUE if k == "pred_adj_P" else ORANGE if k == "pred_zhd" else GREY for k in order],
            xerr=[[mP[k]["MAE"] - mP[k]["MAE_ci"][0] for k in order], [mP[k]["MAE_ci"][1] - mP[k]["MAE"] for k in order]], ecolor="#444", capsize=2)
    ax.set_xlabel("Held-out MAE (pickups per zone-hour); bars = 95% day-block bootstrap CI")
    _save(fig, out, "model_comparison.png")

    # 2. effect of weather (paired differences)
    wdf = R["P"]["weather_diffs"]
    rows = [("Baseline + rainfall adjustment", wdf["adj_P_vs_zhd"]),
            ("Baseline + temperature adjustment", wdf["adj_T_vs_zhd"]),
            ("Baseline + temp. + rain adjustment", wdf["adj_TP_vs_zhd"]),
            ("All 4 months: baseline + temperature", R["T"]["adj_T_vs_zhd"]),
            ("LightGBM: add temperature", wdf["lgb_W1_vs_W0"]),
            ("LightGBM: add temp. + precip.", wdf["lgb_W2_vs_W0"]),
            ("Poisson GLM: add temp. + precip.", wdf["glm_W2_vs_W0"]),
            ("LightGBM, Oct blank precip = 0", R["sens_oct_zero"]["diff"])]
    if R.get("sens_jfk"):
        rows.append(("LightGBM, JFK weather", R["sens_jfk"]["diff"]))
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    for i, (lab, d) in enumerate(rows[::-1]):
        ax.errorbar(d["dMAE"], i, xerr=[[d["dMAE"] - d["dMAE_ci"][0]], [d["dMAE_ci"][1] - d["dMAE"]]], fmt="o", color=BLUE if d["dMAE_ci"][1] < 0 else "#888", ecolor="#333", capsize=3)
    ax.axvline(0, color="#666", ls=":"); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]])
    ax.set_xlabel("Change in held-out MAE vs same model without that weather (95% CI; <0 = helps)")
    _save(fig, out, "weather_effect.png")

    # 3. held-out month
    pm = pd.DataFrame(R["P"]["per_month"]); pm = pm[pm.model.isin(["pred_zhd", "pred_adj_P", "pred_lgb_W2"])]
    fig, ax = plt.subplots(figsize=(6.6, 2.8)); w = .26
    for j, (k, c) in enumerate((("pred_zhd", ORANGE), ("pred_adj_P", BLUE), ("pred_lgb_W2", GREY))):
        g = pm[pm.model == k]; ax.bar(np.arange(len(g)) + (j - 1) * w, g.MAE, w, color=c, label=NAMES[k])
    ax.set_xticks(range(3)); ax.set_xticklabels([MONTHS[m] for m in sorted(pm.month.unique())])
    ax.set_ylabel("MAE (pickups per zone-hour)"); ax.set_xlabel("Held-out month (models trained on the others)"); ax.legend(fontsize=7, frameon=False)
    _save(fig, out, "error_by_month.png")

    # 4. importance
    imp = pd.DataFrame(R["importance"]).sort_values("mean")
    fig, ax = plt.subplots(figsize=(6.6, 2.6))
    ax.barh(imp.group, imp["mean"], color=[BLUE if g in ("Location (zone)", "Hour of day", "Day of week") else AQUA for g in imp.group])
    ax.set_xlabel("Increase in held-out MAE when shuffled (LightGBM with weather, mean of 3 folds)")
    _save(fig, out, "importance.png")

    # 5. descriptive weather association
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=True)
    for ax, key, t in zip(axs, ("temperature", "precipitation"), ("Temperature (°C)", "Precipitation (previous 60 min)")):
        r = R["weather_effects"][key]; x = np.arange(len(r))
        ax.bar(x, [q["ratio"] for q in r], color=BLUE, yerr=[[q["ratio"] - q["lo"] for q in r], [q["hi"] - q["ratio"] for q in r]], ecolor="#444", capsize=2)
        ax.axhline(1, color="#666", ls=":"); ax.set_xticks(x); ax.set_xticklabels([q["bin"].replace(" (", "\n(") for q in r], fontsize=6, rotation=35 if key == "temperature" else 0, ha="right" if key == "temperature" else "center")
        ax.set_xlabel(t); ax.set_ylim(.7, 1.3)
    axs[0].set_ylabel("Demand ÷ typical (same month, hour, weekday)")
    _save(fig, out, "weather_association.png")

    # 6. held-out July week
    P = D["P"]; wk = P[(P.hour_start_local >= "2025-07-14") & (P.hour_start_local < "2025-07-21")]
    c = wk.groupby("hour_start_local").agg(y=(Y, "sum"), p=("pred_adj_P", "sum"), b=("pred_zhd", "sum"))
    fig, ax = plt.subplots(figsize=(6.6, 2.7))
    ax.plot(c.index, c.y, color=INK, lw=1.6, label="Actual"); ax.plot(c.index, c.p, color=BLUE, lw=1.4, label="Baseline x rainfall adjustment")
    ax.plot(c.index, c.b, color=ORANGE, lw=1.1, ls=":", label="Baseline")
    ax.set_ylabel("Citywide pickups per hour"); ax.set_xlabel("Held-out week, 14-20 July 2025"); ax.legend(frameon=False, fontsize=7)
    fig.autofmt_xdate(); _save(fig, out, "july_week.png")


def tables(R):
    """Tidy DataFrames of every reported result (shown in the notebook, cited in the report)."""
    N = NAMES
    ci = lambda v, k, d=2: f"[{v[k][0]:.{d}f}, {v[k][1]:.{d}f}]"
    def metric_table(m):
        t = pd.DataFrame([{"Model": N[k], "MAE": v["MAE"], "MAE 95% CI": ci(v, "MAE_ci"), "RMSE": v["RMSE"], "R²": v["R2"],
                           "R² 95% CI": ci(v, "R2_ci", 3), "Poisson dev.": v["PoissonDev"], "WAPE": v["WAPE"]} for k, v in m.items()])
        return t.sort_values("MAE").reset_index(drop=True)
    out = {"primary": metric_table(R["P"]["metrics"]), "temperature_all_months": metric_table(R["T"]["metrics"])}
    W = R["P"]["weather_diffs"]
    rows = [("Baseline + rainfall adjustment vs baseline", W["adj_P_vs_zhd"], "Jan/Apr/Jul"),
            ("Baseline + temperature adjustment vs baseline", W["adj_T_vs_zhd"], "Jan/Apr/Jul"),
            ("Baseline + temp. & rain adjustment vs baseline", W["adj_TP_vs_zhd"], "Jan/Apr/Jul"),
            ("Baseline + temperature adjustment vs baseline", R["T"]["adj_T_vs_zhd"], "all 4 months"),
            ("LightGBM + temperature vs LightGBM no weather", W["lgb_W1_vs_W0"], "Jan/Apr/Jul"),
            ("LightGBM + temp. & precip. vs LightGBM no weather", W["lgb_W2_vs_W0"], "Jan/Apr/Jul"),
            ("Poisson GLM + temp. & precip. vs GLM no weather", W["glm_W2_vs_W0"], "Jan/Apr/Jul"),
            ("LightGBM, Oct blank precip. = 0 (assumption)", R["sens_oct_zero"]["diff"], "Oct only"),]
    if R.get("sens_jfk"):
        rows.append(("LightGBM + weather vs no weather, JFK station", R["sens_jfk"]["diff"], "Jan/Apr/Jul"))
    out["weather_effect"] = pd.DataFrame([{"Comparison": a, "Test months": c, "Change in MAE": d["dMAE"], "95% CI": ci(d, "dMAE_ci", 3),
                                           "Verdict": "better" if d["dMAE_ci"][1] < 0 else ("worse" if d["dMAE_ci"][0] > 0 else "no clear change")} for a, d, c in rows])
    pm = pd.DataFrame(R["P"]["per_month"]); pm["Model"] = pm.model.map(N); pm["month"] = pm.month.map(MONTHS)
    out["by_month_MAE"] = pm.pivot(index="Model", columns="month", values="MAE").round(2)
    out["by_month_R2"] = pm.pivot(index="Model", columns="month", values="R2").round(3)
    out["rain_vs_dry"] = pd.DataFrame(R["P"]["rain_vs_dry"]).rename(columns={"condition": "Held-out hours", "n_rows": "Rows", "mean_pickups": "Mean pickups",
                          "MAE_zhd": "MAE baseline", "MAE_W0": "MAE LightGBM no weather", "MAE_adj": "MAE baseline x rain adj.", "MAE_W2": "MAE LightGBM + weather"})
    out["importance"] = pd.DataFrame(R["importance"]).round(3)
    out["worst_days"] = pd.DataFrame(R["worst_days"])
    out["folds"] = pd.DataFrame([{"Held-out month": f["test_month"], "Inner validation month": f["inner_val_month"], "Training rows": f["n_train"],
                                  **f["params"], "Trees (no wx / +temp / +temp+precip)": "/".join(str(f["rounds"][s]) for s in ("W0", "W1", "W2"))} for f in R["P"]["folds"]])
    if R.get("cv_weeks"):
        out["weekly_cv"] = pd.DataFrame(R["cv_weeks"]).round(3)
    out["coverage"] = pd.DataFrame(R["coverage"])
    return out


def save_report_figures(R, D, out):
    """Compact versions (3.3 in wide, 7 pt type) sized for the two-column report."""
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.titlesize": 7.5}):
        Y = "pickup_count"; df = D["df"]
        # EDA heatmap
        city = df.groupby("hour_start_utc").agg(t=(Y, "sum"), h=("hour", "first"), d=("day_of_week", "first")).reset_index()
        hm = city.groupby(["d", "h"]).t.mean().unstack() / 1000
        fig, ax = plt.subplots(figsize=(3.3, 1.9))
        im = ax.imshow(hm.values, aspect="auto", cmap="Blues")
        ax.set_yticks(range(7)); ax.set_yticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
        ax.set_xticks(range(0, 24, 3)); ax.set_xlabel("Hour of day (NYC local)")
        cb = fig.colorbar(im, ax=ax, pad=0.02); cb.set_label("citywide pickups per hour (thousands)", fontsize=6)
        fig.tight_layout(pad=.4); fig.savefig(out / "r_heatmap.png", dpi=300, facecolor="white"); plt.close(fig)

        # weather association (descriptive)
        fig, axs = plt.subplots(1, 2, figsize=(3.3, 1.9), sharey=True, gridspec_kw={"width_ratios": [8, 4]})
        for ax, key, t in zip(axs, ("temperature", "precipitation"), ("Temperature (°C)", "Rain, previous 60 min")):
            r = R["weather_effects"][key]; x = np.arange(len(r))
            ax.bar(x, [q["ratio"] for q in r], color=BLUE, yerr=[[q["ratio"] - q["lo"] for q in r], [q["hi"] - q["ratio"] for q in r]], ecolor="#333", error_kw={"lw": .7}, capsize=1.2)
            ax.axhline(1, color="#666", ls=":", lw=.8); ax.set_xticks(x)
            ax.set_xticklabels([q["bin"].replace(" to ", "–") if key == "temperature" else {"dry (0)": "dry", "light (0-1 mm)": "<1", "moderate (1-2.5 mm)": "1–2.5", "heavy (>2.5 mm)": ">2.5"}[q["bin"]] for q in r],
                               rotation=45 if key == "temperature" else 0, ha="right" if key == "temperature" else "center")
            ax.set_xlabel(t + (" (mm)" if key == "precipitation" else "")); ax.set_ylim(.85, 1.3)
        axs[0].set_ylabel("Demand ÷ typical for\nsame month, hour, weekday")
        fig.tight_layout(pad=.4); fig.savefig(out / "r_association.png", dpi=300, facecolor="white"); plt.close(fig)

        # weather effect forest
        W = R["P"]["weather_diffs"]
        rows = [("Rain adj. (Jan/Apr/Jul)", W["adj_P_vs_zhd"]), ("Temp. adj. (Jan/Apr/Jul)", W["adj_T_vs_zhd"]),
                ("Temp.+rain adj. (Jan/Apr/Jul)", W["adj_TP_vs_zhd"]), ("Temp. adj. (all 4 months)", R["T"]["adj_T_vs_zhd"]),
                ("LightGBM +temp.+precip.", W["lgb_W2_vs_W0"]), ("Poisson GLM +temp.+precip.", W["glm_W2_vs_W0"])]
        fig, ax = plt.subplots(figsize=(3.3, 1.9))
        for i, (lab, d) in enumerate(rows[::-1]):
            ax.errorbar(d["dMAE"], i, xerr=[[d["dMAE"] - d["dMAE_ci"][0]], [d["dMAE_ci"][1] - d["dMAE"]]], fmt="o", ms=3.5,
                        color=BLUE if d["dMAE_ci"][1] < 0 else "#888", ecolor="#333", elinewidth=.8, capsize=2)
        ax.axvline(0, color="#666", ls=":", lw=.8); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]])
        ax.set_xlabel("Change in held-out MAE (<0 = weather helps)")
        fig.tight_layout(pad=.4); fig.savefig(out / "r_weather_effect.png", dpi=300, facecolor="white"); plt.close(fig)

        # appendix: importance + by month
        imp = pd.DataFrame(R["importance"]).sort_values("mean")
        fig, ax = plt.subplots(figsize=(3.3, 1.5))
        ax.barh(imp.group, imp["mean"], color=[BLUE if g in ("Location (zone)", "Hour of day", "Day of week") else AQUA for g in imp.group])
        ax.set_xlabel("Rise in held-out MAE when shuffled (LightGBM + weather)")
        fig.tight_layout(pad=.4); fig.savefig(out / "r_importance.png", dpi=300, facecolor="white"); plt.close(fig)
        pm = pd.DataFrame(R["P"]["per_month"]); pm = pm[pm.model.isin(["pred_zhd", "pred_adj_P", "pred_lgb_W2"])]
        fig, ax = plt.subplots(figsize=(3.3, 1.7)); w = .26
        for j, (k, c) in enumerate((("pred_zhd", ORANGE), ("pred_adj_P", BLUE), ("pred_lgb_W2", GREY))):
            g = pm[pm.model == k]; ax.bar(np.arange(len(g)) + (j - 1) * w, g.MAE, w, color=c, label=NAMES[k].replace("LightGBM (+ temperature + precipitation)", "LightGBM + weather"))
        ax.set_xticks(range(3)); ax.set_xticklabels([MONTHS[m] for m in sorted(pm.month.unique())]); ax.set_ylabel("MAE"); ax.set_xlabel("Held-out month")
        ax.legend(fontsize=5.5, frameon=False, loc="upper left", ncol=1); ax.set_ylim(0, pm.MAE.max() * 1.45)
        fig.tight_layout(pad=.4); fig.savefig(out / "r_by_month.png", dpi=300, facecolor="white"); plt.close(fig)

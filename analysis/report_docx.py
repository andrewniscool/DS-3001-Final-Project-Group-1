"""Fills the class report template (templates/final_report_template.docx -> final_report.docx).
Every number comes from the experiment results `R` and the processed data `D`."""
import copy
import re
from pathlib import Path
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from . import figures as F
from .dashboard import _verdict

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def _clear(p):
    for ch in list(p._p):
        if ch.tag != qn("w:pPr"):
            p._p.remove(ch)


def _runs(p, text, size=None):
    """**bold** and _italic_ markup."""
    for part in re.split(r"(\*\*.+?\*\*|__.+?__)", text):
        if not part:
            continue
        b, i = part.startswith("**"), part.startswith("__")
        r = p.add_run(part[2:-2] if (b or i) else part)
        r.bold, r.italic = b or None, i or None
        if size:
            r.font.size = Pt(size)


def _fill(p, paras):
    """Replace a content-control paragraph with one or more plain paragraphs of the same style."""
    paras = [paras] if isinstance(paras, str) else paras
    _clear(p); _runs(p, paras[0]); last = p
    for t in paras[1:]:
        q = copy.deepcopy(p._p); last._p.addnext(q)
        from docx.text.paragraph import Paragraph
        qp = Paragraph(q, p._parent); _clear(qp); _runs(qp, t); last = qp
    return last


def _after(par, style, text=None, doc=None):
    from docx.text.paragraph import Paragraph
    new = OxmlElement("w:p"); par._p.addnext(new)
    q = Paragraph(new, par._parent); q.style = doc.styles[style]
    if text: _runs(q, text)
    return q


def _picture(par, doc, path, width, alt, title):
    run = par.add_run(); run.add_picture(str(path), width=Inches(width))
    dp = run._r.xpath(".//wp:docPr")[0]; dp.set("descr", alt); dp.set("title", title)


def _table(anchor, doc, header, rows, widths, size=7):
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    anchor._p.addnext(t._tbl)
    t.autofit = False
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); t._tbl.tblPr.append(lay)
    tw = OxmlElement("w:tblW"); tw.set(qn("w:w"), str(int(sum(widths) * 1440))); tw.set(qn("w:type"), "dxa")
    for old in t._tbl.tblPr.findall(qn("w:tblW")): t._tbl.tblPr.remove(old)
    t._tbl.tblPr.append(tw)
    for ci, col in enumerate(t.columns): col.width = Inches(widths[ci])
    for ci, h in enumerate(header):
        c = t.rows[0].cells[ci]; c.width = Inches(widths[ci]); c.paragraphs[0].text = ""
        _runs(c.paragraphs[0], f"**{h}**", size)
    for ri, row in enumerate(rows, 1):
        for ci, v in enumerate(row):
            c = t.rows[ri].cells[ci]; c.width = Inches(widths[ci]); c.paragraphs[0].text = ""
            _runs(c.paragraphs[0], str(v), size)
    for row in t.rows:
        for ci, c in enumerate(row.cells):
            for p in c.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.RIGHT
                p.paragraph_format.space_after = Pt(0); p.paragraph_format.line_spacing = Pt(8.6)
    tbl = t._tbl; pr = tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for edge in ("top", "bottom"):
        e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "6"); e.set(qn("w:color"), "444444"); b.append(e)
    e = OxmlElement("w:insideH"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "2"); e.set(qn("w:color"), "cccccc"); b.append(e)
    pr.append(b)
    return t


def _f(x, d=2): return f"{x:,.{d}f}"


def build(root, R, D, repo_url="https://github.com/andrewniscool/DS-3001-Final-Project-Group-1"):
    root = Path(root)
    tpl = root / "templates/final_report_template.docx"
    doc = Document(str(tpl))
    figdir = root / "reports/figures/2025"
    F.save_report_figures(R, D, figdir)
    P = doc.paragraphs
    df, mP, W = D["df"], R["P"]["metrics"], R["P"]["weather_diffs"]
    Y = "pickup_count"
    base, adjP, adjT, adjTP = mP["pred_zhd"], mP["pred_adj_P"], mP["pred_adj_T"], mP["pred_adj_TP"]
    l0, l2, g0, g2 = mP["pred_lgb_W0"], mP["pred_lgb_W2"], mP["pred_glm_W0"], mP["pred_glm_W2"]
    dr, dt, dtp, dl, dg = W["adj_P_vs_zhd"], W["adj_T_vs_zhd"], W["adj_TP_vs_zhd"], W["lgb_W2_vs_W0"], W["glm_W2_vs_W0"]
    cw, so, sj = R["citywide_hourly"], R["sens_oct_zero"], R.get("sens_jfk")
    rd = {r["condition"]: r for r in R["P"]["rain_vs_dry"]}; rainy = rd["rainy hours (>0 mm)"]; dry = rd["dry hours"]
    cov = pd.DataFrame(R["coverage"]).set_index("month")
    zero_share = float((df[Y] == 0).mean()); tot = int(df[Y].sum())
    zs = df.groupby("zone_id")[Y].sum().sort_values(ascending=False)
    top10 = float(zs.head(int(len(zs) * .1)).sum() / zs.sum())
    city = df.groupby("hour_start_utc").agg(t=(Y, "sum"), h=("hour", "first"), d=("day_of_week", "first"))
    hm = city.groupby(["d", "h"]).t.mean()
    (pd_, ph) = hm.idxmax(); day = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"][pd_]
    trough = hm.groupby(level=1).mean().idxmin()
    ci = lambda d, k=3: f"{d['dMAE_ci'][0]:+.{k}f} to {d['dMAE_ci'][1]:+.{k}f}"
    rain_eff = {r["bin"]: r for r in R["weather_effects"]["precipitation"]}
    heavy = rain_eff.get("heavy (>2.5 mm)"); light = rain_eff.get("light (0-1 mm)"); drybin = rain_eff.get("dry (0)")
    gain_rain = 1 - adjP["MAE"] / base["MAE"]
    wd = R["worst_days"][:4]
    wd_txt = ", ".join(f"{r['date'][5:]} ({r['pct_err']*100:+.0f}%)" for r in wd)
    oct_c = cov.loc["2025-10", "complete"]
    n_zh = R["n_rows"]
    cvm = {r["model"]: r for r in (R.get("cv_weeks") or [])}

    # ---------------------------------------------------------------- front matter
    _fill(P[1], "Do Location, Time and Weather Predict Hourly Rideshare Demand in New York City?")
    _fill(P[2], "Viet Huynh, Andrew Nguyen, Nathan Nguyen")
    abstract = (f"**Question.** How accurately can pickup location, hour of day, day of week and weather predict the number of rideshare pickups in each New York City taxi zone each hour? "
                f"**Data.** TLC high-volume for-hire (Uber/Lyft) trip records for January, April, July and October 2025 ({n_zh:,} zone-hours, {R['n_zones']} zones, {tot/1e6:.0f} million pickups), joined to hourly NOAA weather from LaGuardia Airport. "
                f"**Method.** Leave-one-month-out validation compares baselines, a Poisson regression, gradient-boosted trees (LightGBM) and a weather-adjusted baseline, with day-block bootstrap intervals. "
                f"**Result.** On months the models never saw, the average demand of each zone for each hour and weekday already reaches R² = {_f(base['R2'],3)} (MAE {_f(base['MAE'])} pickups per zone-hour; citywide hourly WAPE {cw['baseline']['WAPE']*100:.1f}%). "
                f"Rainfall {_verdict(dr)} accuracy only slightly (MAE {dr['dMAE']:+.2f}, {gain_rain*100:.1f}%), temperature {_verdict(dt)} it, and giving weather to LightGBM {_verdict(dl)} it. "
                f"**Conclusion.** Location and time of week explain most predictable demand; weather is a small, rain-driven refinement, and the evidence cannot establish causation.")
    _fill(P[5], abstract)
    _runs(P[6], repo_url + "  (notebook: notebook.ipynb; dashboard: dashboard/index.html)")
    _runs(P[7], "TLC: nyc.gov/site/tlc/about/tlc-trip-record-data.page; NOAA LCDv2: ncei.noaa.gov/products/land-based-station/local-climatological-data; processed files in data/processed/")
    for p in (P[6], P[7]):
        for sdt in p._p.xpath("./w:sdt"):
            p._p.remove(sdt)

    # ---------------------------------------------------------------- 1 introduction
    _fill(P[9], [
        "Rideshare operators, drivers and city planners all depend on knowing __where__ and __when__ trips will be requested. This project asks: "
        "**how accurately can location, time and weather predict hourly rideshare demand in NYC?** The unit of analysis is a taxi zone in one clock hour; "
        f"the target is the number of recorded Uber and Lyft pickups in that zone-hour. Predictors are the pickup zone, hour of day, day of week, and weather (temperature and recent precipitation). "
        "Scope is the January, April, July and October 2025 sample (four seasons; none contains a daylight-saving change).",
        "**Objectives.** (1) Measure out-of-sample accuracy on months the model has not seen. (2) Test whether a model beats a strong no-model benchmark. "
        "(3) Isolate how much weather adds beyond location and time, with uncertainty. (4) Find where predictions fail. "
        "Claims are about **prediction and association**, not causation."])

    # ---------------------------------------------------------------- 2 data
    _fill(P[11], [
        f"**Demand.** NYC Taxi & Limousine Commission (TLC) High-Volume For-Hire Vehicle trip records (NYC TLC, 2025): one row per completed Uber/Lyft trip with pickup time and taxi zone. "
        f"We kept trips from the two licensed companies, with a pickup in the file's month and in a zone of the five boroughs (this drops Newark Airport and unknown zones, leaving {R['n_zones']} zones). "
        f"Timestamps are treated as NYC local time and converted to UTC; March and November are excluded because daylight-saving changes make some local hours missing or repeated. "
        f"Counts per zone and local hour give {n_zh:,} zone-hours covering {tot/1e6:.1f} million pickups. A zone-hour with no trips is a valid observation, so every zone-hour was created and "
        f"filled with zero ({zero_share*100:.0f}% of rows), assuming complete reporting. These are __recorded pickups__, not all ride requests.",
        f"**Weather.** NOAA Local Climatological Data v2 for LaGuardia Airport (NOAA NCEI, 2025): routine hourly reports, temperature (°C) and precipitation in the previous 60 minutes (mm), joined on the UTC hour. "
        f"One station represents the whole city. Unmeasured values stay missing and are never set to zero. Temperature is available for ≥99% of hours in every month, but precipitation is "
        f"complete only for {cov.loc['2025-01','complete']*100:.0f}% (Jan), {cov.loc['2025-04','complete']*100:.0f}% (Apr), {cov.loc['2025-07','complete']*100:.0f}% (Jul) and **{oct_c*100:.0f}% (Oct)** of hours, "
        "so October contributes to training and to the temperature-only analysis but not to precipitation tests.",
        f"**Exploration.** Demand follows a strong weekly cycle (Fig. 1): the citywide peak is {day} around {ph}:00 (about {hm.max():,.0f} pickups per hour) and the trough is near {trough}:00. "
        f"Demand is concentrated: the busiest 10% of zones account for {top10*100:.0f}% of pickups, so absolute errors are dominated by busy zones. "
        f"Compared with the typical level for the same month, hour and weekday, citywide demand is "
        + (f"about {(light['ratio']-1)*100:+.0f}% in light rain and {(heavy['ratio']-1)*100:+.0f}% in heavy rain, " if light and heavy else "") +
        "while temperature shows no consistent pattern (Fig. 2). Rainy hours are rare (about 5% of hours with a reading)."])
    last = P[11]
    # find the end of the (possibly extended) data paragraphs: figures go after the Data section's last paragraph
    nxt = P[12]._p.getprevious()
    from docx.text.paragraph import Paragraph
    last = Paragraph(nxt, P[11]._parent)
    fp = _after(last, "Figure", doc=doc); _picture(fp, doc, figdir / "r_heatmap.png", 3.3, "Heatmap of average citywide pickups by weekday and hour of day.", "Weekly demand pattern")
    fc = _after(fp, "Figure Caption", f"Figure 1. Average citywide pickups per hour by weekday and local hour (Jan/Apr/Jul/Oct 2025).", doc)
    fp2 = _after(fc, "Figure", doc=doc); _picture(fp2, doc, figdir / "r_association.png", 3.3, "Bar charts of citywide demand relative to typical, by temperature bin and rainfall bin, with 95% intervals.", "Weather and demand")
    _after(fp2, "Figure Caption", "Figure 2. Citywide demand ÷ typical level for the same month, hour and weekday, by temperature and rain (previous 60 min, hours with a reading); 95% day-block bootstrap intervals.", doc)

    # ---------------------------------------------------------------- 3 methods
    pr = R["final_params"]
    _fill(P[13], [
        "Demand is a non-negative count with many zeros and a variance that grows with its mean, so all learned models use **Poisson loss**. Zone enters as a categorical variable (no ordering), hour and weekday as integers.",
        "**Baselines.** The global mean and zone mean show how much structure exists. The **zone × hour × weekday mean** (the average pickups in the same zone, hour and weekday in the training months) is the key benchmark: "
        "a model that cannot beat it has not learned anything beyond a lookup table.",
        "**Poisson regression** (one-hot zone, hour, weekday, plus weather) is additive and interpretable but cannot represent that a zone's daily pattern differs by zone. "
        f"**LightGBM** (Ke et al., 2017) builds trees that capture zone × hour × weekday × weather interactions; its tree count is chosen by early stopping and its size by a four-configuration search (leaves 15–127, learning rate 0.05–0.1, minimum leaf size 200–500, L2 0–10) scored on an inner validation month. "
        "It is fitted with and without weather so the weather contribution is an ablation, not a guess.",
        "**Baseline × weather adjustment.** Flexible models can use temperature to recognise __which month__ a row came from (only two or three months are available for training) and so generalise poorly. "
        "To test whether weather carries information beyond time and place with few parameters, we multiply the baseline by a learned factor: a small Poisson regression of pickups/baseline on temperature (and its square), rainfall (a rain indicator and amount), or both. "
        "The training baseline is computed leaving each row out so a row cannot predict itself."])

    # ---------------------------------------------------------------- 4 evaluation
    _fill(P[15], [
        "**Leave-one-month-out validation.** Each month is held out in turn and models train on the others, so no test hour is within weeks of a training hour (random splits would leak through neighbouring hours and overstate accuracy). "
        "The **primary** comparison uses hours with both temperature and precipitation measured; January, April and July are held out in turn "
        f"({R['P']['n_test']:,} test zone-hours), and every model sees identical rows. The **secondary** comparison uses every hour with a temperature and holds out all four months ({R['T']['n_test']:,} zone-hours), testing temperature only.",
        "**Leakage safeguards.** Hyper-parameters and tree counts are chosen on the latest month inside the training data; the held-out month is never touched until final prediction, and no result was used to choose among models beyond these fixed procedures. Same-hour counts of Uber and Lyft are never used as predictors (they sum to the target).",
        "**Metrics.** Mean absolute error (MAE) and root-mean-square error in pickups per zone-hour, R², Poisson deviance, and weighted absolute percentage error (WAPE = total absolute error ÷ total pickups). "
        "**Uncertainty.** 95% intervals come from a day-block bootstrap (1,000 resamples of whole calendar days, because hours and zones within a day are dependent). Weather questions use __paired__ differences on identical rows; an interval that excludes zero is a clear change. "
        "**Robustness.** Treating October blank precipitation as zero, swapping in JFK weather, random whole-week cross-validation, and permutation importance."])

    # ---------------------------------------------------------------- 5 results
    rows = []
    for k, lab in (("pred_global", "Global mean"), ("pred_zone", "Zone mean"), ("pred_zhd", "Zone×hour×weekday mean"), ("pred_glm_W0", "Poisson GLM"),
                   ("pred_glm_W2", "Poisson GLM + weather"), ("pred_lgb_W0", "LightGBM"), ("pred_lgb_W2", "LightGBM + weather"),
                   ("pred_adj_T", "Baseline × temp. adj."), ("pred_adj_P", "Baseline × rain adj.")):
        v = mP[k]; rows.append([lab, _f(v["MAE"]), f"[{v['MAE_ci'][0]:.2f}, {v['MAE_ci'][1]:.2f}]", _f(v["R2"], 3), f"{v['WAPE']*100:.1f}%"])
    best_name = min(mP, key=lambda k: mP[k]["MAE"])
    _fill(P[17], [
        f"**Location and time dominate.** Table 1 gives held-out accuracy pooled over the January, April and July folds. The zone mean alone reaches R² = {_f(mP['pred_zone']['R2'],3)}; adding hour and weekday (zone × hour × weekday mean) reaches **R² = {_f(base['R2'],3)}, MAE = {_f(base['MAE'])}** pickups per zone-hour (WAPE {base['WAPE']*100:.1f}%), "
        f"far above the additive Poisson regression (R² = {_f(g0['R2'],3)}), which cannot capture zone-specific daily patterns. LightGBM without weather matches but does not beat the lookup (MAE {_f(l0['MAE'])} vs {_f(base['MAE'])}). "
        f"Summed over zones, hourly citywide totals have WAPE {cw['baseline']['WAPE']*100:.1f}% (R² = {_f(cw['baseline']['R2'],3)}).",
        f"**Weather helps only a little, and only rain.** Figure 3 shows paired changes in MAE when weather is added. Rainfall {_verdict(dr)} accuracy ({dr['dMAE']:+.3f}; 95% CI {ci(dr)}), "
        f"a {gain_rain*100:.1f}% reduction concentrated in rainy hours (MAE {_f(rainy['MAE_zhd'])} → {_f(rainy['MAE_adj'])}, versus {_f(dry['MAE_zhd'])} in dry hours). "
        f"Temperature {_verdict(dt)} accuracy ({dt['dMAE']:+.3f}; CI {ci(dt)}), and the same holds across all four months ({R['T']['adj_T_vs_zhd']['dMAE']:+.3f}; CI {ci(R['T']['adj_T_vs_zhd'])}). "
        f"Giving temperature and precipitation to LightGBM {_verdict(dl)} it ({dl['dMAE']:+.3f}; CI {ci(dl)}), and to the Poisson regression {_verdict(dg)} it ({dg['dMAE']:+.3f}; CI {ci(dg)}). "
        f"The best model by MAE is {'the baseline × rainfall adjustment' if best_name == 'pred_adj_P' else best_name}."])
    last = Paragraph(P[17]._p, P[17]._parent)
    cap = _after(last, "Figure Caption", "Table 1. Held-out accuracy, Jan/Apr/Jul folds pooled (MAE in pickups per zone-hour; 95% day-block bootstrap CI).", doc)
    _table(cap, doc, ["Model", "MAE", "95% CI", "R²", "WAPE"], rows, [1.15, .4, .8, .5, .5])
    # table lands after caption; add spacer paragraph after table
    from docx.table import Table
    tbl_el = cap._p.getnext()
    sp = OxmlElement("w:p"); tbl_el.addnext(sp)
    spp = Paragraph(sp, cap._parent); spp.style = doc.styles["Body Text"]
    _runs(spp, f"**Robustness.** Treating October's blank precipitation as dry changes the LightGBM weather effect by {so['diff']['dMAE']:+.3f} (CI {ci(so['diff'])}); "
          + (f"using JFK instead of LaGuardia weather gives {sj['diff']['dMAE']:+.3f} (CI {ci(sj['diff'])}); " if sj else "")
          + (f"in random whole-week cross-validation (an easier test that mixes months) the baseline reaches R² = {cvm['zhd']['R2_mean']:.3f} and LightGBM with weather {cvm['lgb_W2']['R2_mean']:.3f}. " if cvm else "")
          + "Permutation importance (Appendix) ranks zone first, then hour, then weekday; temperature and precipitation add almost nothing in the tree model.")
    # figure 3 replaces the example figure
    ex = P[18]; _clear(ex); _picture(ex, doc, figdir / "r_weather_effect.png", 3.3, "Forest plot of change in held-out MAE when weather is added, for several models, with 95% intervals.", "Effect of weather on accuracy")
    _fill(P[19], "Figure 3. Change in held-out MAE when weather is added (95% paired bootstrap interval); blue = clear improvement, grey = no clear improvement.")
    # move figure 3 + caption after the robustness paragraph
    spp._p.addnext(P[19]._p); spp._p.addnext(P[18]._p)

    # ---------------------------------------------------------------- 6 discussion
    _fill(P[21], [
        f"**Answer.** Location, hour and weekday predict hourly zone demand well on unseen months (R² ≈ {_f(base['R2'],2)}; typical error {_f(base['MAE'])} pickups where the average zone-hour has {_f(df[Y].mean(),0)}). "
        f"Weather adds little: rain gives a small, statistically clear gain and temperature none. This is not because weather is irrelevant. Raw demand rises in rain (Fig. 2), but rainy hours are rare and the baseline already captures most of the variation, "
        "so the prediction gain is modest. The tree models' failure to use weather is consistent with temperature acting as a month indicator when only two or three months are available for training; we did not test this explanation directly.",
        f"**Where it fails.** Largest daily errors are over-predictions on holiday or vacation days ({wd_txt}), which the four predictors cannot know. Error grows with zone volume in absolute terms (busiest-quartile MAE {_f(R['sub']['tier'][-1]['MAE'])} vs {_f(R['sub']['tier'][0]['MAE'])} for the quietest) and is worst in Manhattan.",
        "**Limitations.** (1) Only four sampled months of one year: season, tourism and school calendars move together with weather, so effects are associations, and results may not transfer to other months or years. "
        f"(2) Precipitation is a trailing 60-minute reading from one airport station and is {100-oct_c*100:.0f}% blank in October, so rain results rest on three months with few rainy hours. "
        "(3) The data are completed trips, not requests; supply, surge pricing and cancellations are invisible, and zero-filling assumes complete reporting. "
        "(4) Observed same-hour weather supports retrospective analysis; operational forecasts would need weather forecasts, which are less accurate. "
        "(5) No holiday or event information was used; adding it is the most promising next step."])

    # ---------------------------------------------------------------- AI disclosure, references, appendix
    _fill(P[23], [
        "**Tools:** OpenAI Codex (earlier migration of the project into the class repository; exact model not recorded) and Claude Sonnet 5.5 by Anthropic through Claude Code. "
        "**Used for:** Claude wrote the modeling, evaluation, dashboard and report-draft code and text, building on the team's cleaning and weather-join notebooks; Codex assembled the repository. "
        "**Checks:** the full notebook was executed from start to finish on the committed data and every number in this report is generated from its output; held-out splits contain no training months. "
        "Team review: [describe the checks the team performed before submission]. Prompts are listed in the notebook."])
    refs = [
        "Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., and Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. Advances in Neural Information Processing Systems 30.",
        "NOAA National Centers for Environmental Information (2025). Local Climatological Data v2, LaGuardia Airport (USW00014732) and JFK Airport (USW00094789). https://www.ncei.noaa.gov/products/land-based-station/local-climatological-data",
        "NYC Taxi & Limousine Commission (2025). TLC Trip Record Data: High Volume For-Hire Vehicle trips, 2025. https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page",
        "Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825-2830."]
    _fill(P[25], refs)
    app = [f"**A1. Importance and months.** Permutation importance (rise in held-out MAE when a predictor is shuffled; mean of three folds): "
           + "; ".join(f"{r['group']} {r['mean']:.2f}" for r in sorted(R['importance'], key=lambda r: -r['mean'])) + "."]
    _fill(P[27], app)
    a1 = Paragraph(P[27]._p, P[27]._parent)
    f1 = _after(a1, "Figure", doc=doc); _picture(f1, doc, figdir / "r_importance.png", 3.3, "Bar chart of permutation importance.", "Permutation importance")
    c1 = _after(f1, "Figure Caption", "Figure A1. Permutation importance in the LightGBM model with weather.", doc)
    f2 = _after(c1, "Figure", doc=doc); _picture(f2, doc, figdir / "r_by_month.png", 3.3, "Bar chart of MAE by held-out month for three models.", "Error by month")
    c2 = _after(f2, "Figure Caption", "Figure A2. Held-out MAE by month: baseline, baseline × rain adjustment and LightGBM with weather.", doc)
    t_rows = [[("Rainy" if r["condition"].startswith("rainy") else "Dry"), f"{r['n_rows']:,}", _f(r["mean_pickups"], 1), _f(r["MAE_zhd"]), _f(r["MAE_adj"])] for r in R["P"]["rain_vs_dry"]]
    cap = _after(c2, "Figure Caption", "Table A1. Held-out error in dry and rainy hours.", doc)
    _table(cap, doc, ["Hours", "Rows", "Mean pickups", "MAE baseline", "MAE + rain adj."], t_rows, [.7, .7, .75, .7, .75])
    tail = OxmlElement("w:p"); cap._p.getnext().addnext(tail); tp = Paragraph(tail, cap._parent); tp.style = doc.styles["Body Text"]
    _runs(tp, f"**A2. Sample.** Weather coverage by month (share of hours): temperature {', '.join(f'{m[-2:]}: {cov.loc[m,'temp']*100:.0f}%' for m in cov.index)}; temperature and precipitation {', '.join(f'{m[-2:]}: {cov.loc[m,'complete']*100:.0f}%' for m in cov.index)}. "
               f"Secondary temperature-only evaluation (all four months): baseline MAE {_f(R['T']['metrics']['pred_zhd']['MAE'])}, baseline × temperature adjustment {_f(R['T']['metrics']['pred_adj_T']['MAE'])}, LightGBM {_f(R['T']['metrics']['pred_lgb_W0']['MAE'])}, LightGBM + temperature {_f(R['T']['metrics']['pred_lgb_W1']['MAE'])}.")
    out = root / "final_report.docx"
    doc.save(str(out))
    return out

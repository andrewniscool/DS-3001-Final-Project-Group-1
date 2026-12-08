# DS 3001 Semester Project

Weather integration, pickup prediction, and model evaluation are complete. Using all 12 months of 2024 for training, the calendar-and-zone baseline with a Poisson regression adjustment for rainfall and temperature achieved **15.04 mean absolute error (MAE)**, down from **15.29** for the baseline alone. Both scores use the same 592,382 held-out 2025 zone-hours. See the [cross-year results](#cross-year-holdout).

## Project information

- **Project title:** NYC rideshare demand
- **Team members:** Viet Huynh, Andrew Nguyen, Nathan Nguyen
- **Repository URL:** https://github.com/andrewniscool/project_template

## Final project files

- [Final report](final_report.docx) uses the course Word template.
- [Main notebook](notebook.ipynb) reproduces the exploratory analysis and both evaluations.
- [Data README](data/README.md) documents the included data, sources, and rebuild steps.

## Reproduce the analysis

Use Python 3.13 (the original environment used Python 3.13.7). From this repo:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Open `notebook.ipynb`, select this repo's `.venv` kernel, restart it, and run
every cell. This is the entry point for both evaluations. It loads the included
processed datasets, imports the modeling code from `analysis/`, and saves the
results and figures for both evaluations. The three notebooks in `notebooks/`
rebuild the inputs when needed. The [data README](data/README.md) documents
those steps and the 2024 rebuild script. `scripts/compare_weather.py` reproduces
the [earlier linear weather comparison](reports/model_comparison.md).

## Within-2025 evaluation

**Evaluation design.** Leave-one-month-out: each month is held out in turn, models train on the other months, hyper-parameters are tuned
on an inner training month, and 95% intervals come from a day-block bootstrap. The **primary** comparison uses hours with complete
weather (January, April, July held out). A **secondary** temperature-only comparison covers all four months. Sensitivity checks treat October precipitation blanks as dry and substitute JFK weather for LaGuardia weather. See the [saved results](results/metrics.json).

## Cross-year holdout

The baseline predicts average 2024 pickups for the same taxi zone, day of week,
and hour of day. The weather variants multiply that baseline by a factor learned
with Poisson regression using rainfall, temperature, or both. LightGBM is part of
the separate 2025 leave-one-month-out evaluation.

Both training windows use the same 592,382 weather-complete zone-hours in
January, April, July, and October 2025. October contributes 76 of its 744 hours.
MAE is the average absolute prediction error in pickups per taxi zone per hour.

| 2024 training window | Calendar + zone | Rainfall only | Temperature only | Rainfall + temperature |
| --- | ---: | ---: | ---: | ---: |
| January, April, July, October | 15.77 | 15.62 | 15.69 | **15.56** |
| All 12 months | 15.29 | 15.11 | 15.22 | **15.04** |

Run `python -m analysis.cross_year` to reproduce this section independently.
The output files are
[metrics](results/cross_year_weather_variants.json) and the
[comparison chart](reports/figures/cross_year_weather_variants.png).

## Optional dashboard

Open the [interactive dashboard](dashboard/index.html) in a browser to explore
2025 pickup patterns and within-2025 model errors. The rainfall what-if tool
shows estimated hourly pickups by taxi zone and weekday under four rainfall
scenarios. The main notebook regenerates the dashboard and can download the TLC
shapefile for its optional map when internet access is available.

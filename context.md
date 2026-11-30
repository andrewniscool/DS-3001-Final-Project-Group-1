# NYC rideshare demand project handoff

This is the UVA DS 3001 project. Start with the root [notebook.ipynb](notebook.ipynb), which contains descriptive analysis, the original within-2025 evaluation and dashboard, and a cross-year holdout. The target is combined recorded Uber and Lyft pickups per local hour in each of 262 NYC taxi zones.

## Cross-year experiment

The calendar baseline uses the historical mean for the same zone, weekday, and local hour. The weather models multiply that baseline by a factor fitted with Poisson regression. Rain inputs indicate whether it rained and how much fell, capped at 5 mm. Temperature uses standardized temperature and its square. The combined model uses all four terms from the same LaGuardia station.

We trained on January, April, July, and October 2024, then repeated with all twelve months of 2024. Every model was tested on the same 592,382 zone-hours from January, April, July, and October 2025. All variants within a training window used the same weather-complete training rows. The two windows contained 768,970 and 2,271,802 training zone-hours, respectively.

| Training window | Calendar baseline | Rainfall only | Temperature only | Both |
| --- | ---: | ---: | ---: | ---: |
| Four months of 2024 | 15.77 | 15.62 | 15.69 | 15.56 |
| Twelve months of 2024 | 15.29 | 15.11 | 15.22 | **15.04** |

Lower mean absolute error is better. Full-year training improved every variant. The combined adjustment reduced full-year MAE by about 0.25 pickups per zone-hour relative to the baseline, and by about 0.07 compared with rainfall alone. These are holdout point estimates.

## Presentation

1. **Question and scope.** How accurately can we predict hourly rideshare pickups from location, time, and weather? Do more training months help?
2. **Approach and justification.** Train on 2024, hold out 2025, and compare calendar averages and three weather multipliers on identical test rows.
3. **Results and interpretation.** Use the [comparison chart](reports/figures/cross_year_weather_variants.png). The full-year model using both weather inputs had the lowest error. The [exact metrics](results/cross_year_weather_variants.json) contain monthly results and coverage.
4. **Limitations.** Pickups omit unfulfilled demand. One airport's observed weather represents the whole city. A live forecast needs weather information available at prediction time. Only 76 of 744 October 2025 hours have both weather inputs, and the test covers four months.

The notebook's original leave-one-month-out evaluation answers a different question using only 2025 data. The earlier additive weather experiment is preserved under [reports](reports/) and used a different model. Use the cross-year variants chart above for the 4-vs-12-month story. The report-generation cell still uses the original within-2025 results.

For slide drafting, give your coding assistant this file, the linked chart, and the exact metrics. Ask it to match the four presentation sections and keep the two evaluation designs distinct.

# NYC rideshare pickup prediction

We tested whether hourly LaGuardia weather observations improved estimates of recorded Uber and Lyft pickups per NYC taxi zone and hour. Both models trained on January 2025 (194,928 zone-hours) and were evaluated on the same April 2025 rows (188,640 zone-hours). Both months had complete temperature and precipitation coverage in the joined data.

The baseline predicted the January average for the same zone, day of the week, and hour. The second model retained those calendar and zone effects and fit a shared linear adjustment for temperature and precipitation using January data. Predictions were bounded below by zero.

| Model | April MAE | April RMSE |
| --- | ---: | ---: |
| Calendar and zone | 14.9926 | 28.0911 |
| Calendar, zone, and weather | 16.5881 | 29.8591 |

Errors are measured in pickups per zone-hour. Adding weather increased April MAE by 1.60 pickups per zone-hour (10.6%). The calendar and zone baseline performed better on this split.

The experiment covers a single winter-to-spring split and a single airport weather station. The models estimate recorded pickups, and the weather model uses observed historical weather. Its results describe retrospective performance for this model and split. Operational forecasting would require weather inputs available before prediction time. October had sparse precipitation coverage and was excluded from this experiment.

Run `.venv/bin/python scripts/compare_weather.py` from the repository root to reproduce the table. The script reads the January and April LaGuardia demand-weather Parquet files under `data/processed`.

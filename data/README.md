# Project data

## Included analytic data

All paths below are relative to the repository root. Processed files are
versioned so `notebook.ipynb` can run without downloading the large trip inputs.

| Files | Contents |
| --- | --- |
| `data/reference/taxi_zone_lookup.csv` | Official TLC taxi-zone lookup. |
| `data/processed/hourly_demand_2025-{01,04,07,10}.parquet` | Recorded Uber + Lyft pickups, 262 NYC zones per observed hour; 773,424 rows total. |
| `data/processed/weather_hourly_2025.parquet` | LaGuardia (LGA) hourly observed weather; the legacy filename has no station tag. |
| `data/processed/demand_weather_2025-{01,04,07,10}.parquet` | Demand joined to LGA weather. |
| `data/processed/weather_hourly_JFK_2025.parquet` | JFK hourly observed weather. |
| `data/processed/demand_weather_JFK_2025-{01,04,07,10}.parquet` | Demand joined to JFK weather. |
| `data/processed/demand_weather_LGA_2024-MM.parquet` | All 12 months of demand joined to LaGuardia weather for cross-year training. |

Brace notation above lists separate filenames, not a literal filename.
The untagged LGA outputs predate the station-tagged weather notebook: a new
LGA run writes `weather_hourly_LGA_2025.parquet`,
`demand_weather_LGA_2025-MM.parquet`, and `reports/weather_LGA_2025.json`.
The primary notebook uses the committed, untagged 2025 LaGuardia files.

## Original providers and exact inputs

TLC high-volume for-hire vehicle trips, downloaded as Parquet:

- [January 2025](https://d37ci6vzurychx.cloudfront.net/trip-data/fhvhv_tripdata_2025-01.parquet)
- [April 2025](https://d37ci6vzurychx.cloudfront.net/trip-data/fhvhv_tripdata_2025-04.parquet)
- [July 2025](https://d37ci6vzurychx.cloudfront.net/trip-data/fhvhv_tripdata_2025-07.parquet)
- [October 2025](https://d37ci6vzurychx.cloudfront.net/trip-data/fhvhv_tripdata_2025-10.parquet)
- [Taxi-zone lookup CSV](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv)
- [TLC field dictionary](https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_hvfhs.pdf)

NOAA NCEI Local Climatological Data v2, station-year CSVs in SI/metric units:

- [LGA station USW00014732, 2025](https://www.ncei.noaa.gov/oa/local-climatological-data/index.html#v2/access/2025/LCD_USW00014732_2025.csv),
  saved as `data/weather_raw/LCD_USW00014732_2025.csv`.
- [JFK station USW00094789, 2025](https://www.ncei.noaa.gov/oa/local-climatological-data/index.html#v2/access/2025/LCD_USW00094789_2025.csv),
  saved locally as `data/weather_raw/JFK_airport_weather.csv`.
- [NOAA format and units](https://www.ncei.noaa.gov/oa/local-climatological-data/v2/doc/lcdv2_DOCUMENTATION.pdf).

The original download dates were not recorded. Source SHA-256 hashes and URLs
are preserved in
`reports/clean_trips_2025-MM.json`, `reports/hourly_demand_2025-MM.json`,
`reports/weather_2025.json` (LGA), and `reports/weather_JFK_2025.json`.
Any absolute paths in historical reports record the original processing location.

## Recreate the analytic data

1. Install `requirements.txt` in Python 3.13 using the root README setup steps.
2. Create `data/raw/` and `data/weather_raw/`. Download the exact TLC files above
   into `data/raw/` with their original filenames. Keep the zone lookup at
   `data/reference/taxi_zone_lookup.csv`.
3. For each of `2025-01`, `2025-04`, `2025-07`, and `2025-10`, set `MONTH` to
   that value in [the trip cleaning notebook](../notebooks/01_process_trips.ipynb)
   and run all cells. Then set the same `MONTH` in [the hourly aggregation
   notebook](../notebooks/02_hourly_demand.ipynb) and run all cells.
4. Place the NOAA CSVs at the exact paths above. Set `STATION = "LGA"` or
   `"JFK"` in [the weather join notebook](../notebooks/03_weather.ipynb) and run all cells for each
   station. New LGA outputs carry the explicit `LGA` tag noted above; the
   committed legacy LGA files remain available to the primary notebook.
5. Run [the main notebook](../notebook.ipynb) to reproduce the descriptive
   figures and model results.

Raw trip files, raw weather CSVs, and trip-level intermediates are needed only
for a rebuild and are excluded from Git.

## Preparation and quality checks

Trip cleaning keeps Uber (`HV0003`) and Lyft (`HV0005`) records with a pickup
timestamp in the requested month and a valid pickup zone in the five boroughs.
The pipeline retains repeated combinations of carrier, time, and zone because
those fields do not uniquely identify a trip. Hourly aggregation checks unique
zone-hour keys, citywide hour coverage, nonnegative counts, and agreement with
retained pickup totals.

The weather join selects routine airport reports by UTC hour and joins them to
all zones for the corresponding hour. The weather notebook checks unique
weather keys, unchanged demand row counts and pickup totals, and the saved
Parquet files. The monthly reports record missing measurements and source hashes.

## Interpretation and limitations

Pickups measure recorded Uber/Lyft activity, not all ride requests. Source
trip timestamps are assumed to be NYC local wall-clock time before UTC
conversion. The hourly demand pipeline excludes nonexistent spring-forward
hours and ambiguous fall-back hours. Missing zone-hour counts are filled with zero only under the
original complete-reporting assumption; this does not establish provider/zone
reporting completeness. Unprocessed months are excluded, not zero-filled.

Weather is one airport's observed weather for all zones. Numeric-only parsing
keeps missing measurements unknown; trace precipitation is zero with a separate
trace flag. Precipitation represents a preceding-60-minute proxy. In the completed
[cross-year holdout](../README.md#cross-year-holdout), every model is scored on the
same zone-hours with both weather measurements available, including 76 of 744
October hours. The [saved scores](../results/cross_year_weather_variants.json)
include the coverage by month.

### Cross-year training data

The 2024 hourly demand files are `processed/hourly_demand_2024-MM.parquet` and
the LaGuardia joins are `processed/demand_weather_LGA_2024-MM.parquet`. All
twelve months are included. The existing untagged 2025 weather joins are the
LaGuardia test inputs.

To rebuild, download the 2024 TLC files using the same source URL pattern
above, place them in `data/raw/`, and run `python scripts/prepare_demand.py
2024-MM` for each month. The hourly pipeline excludes nonexistent spring
wall-clock hours and ambiguous fall-back hours, accounting for excluded
pickups in each monthly report. Download the
[2024 LaGuardia LCDv2 CSV](https://www.ncei.noaa.gov/oa/local-climatological-data/v2/access/2024/LCD_USW00014732_2024.csv)
into `data/weather_raw/` and run `notebooks/03_weather.ipynb` with
`YEAR = 2024` and `STATION = "LGA"`.

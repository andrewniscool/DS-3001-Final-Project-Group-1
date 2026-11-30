# Project data

Place the data needed to reproduce the project analysis in this directory when
file size, licensing, and privacy requirements allow it.

For any data that cannot be committed, document:

- the original provider and source URL;
- the date and method of access;
- the exact files or records used; and
- the steps needed to recreate the analytic data.

Do not commit private, restricted, or confidential data.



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

Brace notation above lists separate filenames, not a literal filename.
Detailed schemas, time assumptions, filtering rules, and limitations are in
[README.project.md](../README.project.md) and the original preprocessing notebooks.
The untagged LGA outputs predate the station-tagged weather notebook: a new
LGA run writes `weather_hourly_LGA_2025.parquet`,
`demand_weather_LGA_2025-MM.parquet`, and `reports/weather_LGA_2025.json`.
The primary notebook uses the legacy files shipped with this migration.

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

The original download dates were not recorded; do not infer them from file
modification times. These existing files were migrated locally on October 26,
2026. Source SHA-256 hashes and source URLs are preserved in
`reports/clean_trips_2025-MM.json`, `reports/hourly_demand_2025-MM.json`,
`reports/weather_2025.json` (LGA), and `reports/weather_JFK_2025.json`.
Some historical reports contain absolute paths into the old repo; those are
provenance records, not paths required by the notebooks.

## Recreate the analytic data

1. Install `requirements.txt` in Python 3.13 using the root README setup steps.
2. Create `data/raw/` and `data/weather_raw/`. Download the exact TLC files above
   into `data/raw/` with their original filenames. Keep the zone lookup at
   `data/reference/taxi_zone_lookup.csv`.
3. For each of `2025-01`, `2025-04`, `2025-07`, and `2025-10`, set `MONTH` to
   that value in `notebooks/02_process_trips.ipynb`; restart/run all cells.
   Then set the same `MONTH` in `notebooks/03_hourly_demand.ipynb` and
   restart/run all cells. Notebook 01 is optional January inspection.
4. Place the NOAA CSVs at the exact paths above. Set `STATION = "LGA"` or
   `"JFK"` in `notebooks/05_weather.ipynb` and restart/run all cells for each
   station. New LGA outputs carry the explicit `LGA` tag noted above; the
   committed legacy LGA files remain available to the primary notebook.
5. Restart/run `notebook.ipynb` to reproduce the descriptive figures and model
   results using the committed demand and weather data. Notebook 04 also
   reproduces the demand plots.

The class template requires access instructions when data cannot be included.
Raw TLC files are not present locally and must be downloaded to rebuild from
trips. The April/July/October cleaned trip intermediates and both raw weather
CSVs were copied locally from the old repo; they remain ignored by Git and
will not be present in a fresh clone. January's cleaned intermediate must also
be rebuilt. The `.venv` directory is not migrated.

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
into `data/weather_raw/` and run `notebooks/05_weather.ipynb` with
`YEAR = 2024` and `STATION = "LGA"`.

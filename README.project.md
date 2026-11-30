# NYC rideshare demand — UVA DS 3001

This project predicts recorded Uber and Lyft pickups per NYC taxi zone and hour. The weather joins and pickup prediction experiments are complete. In the [cross-year holdout](README.md#cross-year-holdout), the model trained on all 12 months of 2024 combined the calendar-and-zone baseline with a Poisson regression adjustment for rainfall and temperature. It reduced mean absolute error on the 2025 holdout from **15.29 to 15.04 pickups per zone-hour**. See the [analysis notebook](notebook.ipynb) and [saved scores](results/cross_year_weather_variants.json). The sections below document the data pipeline and weather joins.

## Setup in VS Code

Use Python 3.13 (initial run: 3.13.7). From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Install the VS Code Python and Jupyter extensions if needed. Open `notebooks/01_inspect_january.ipynb`, choose `.venv` via **Select Kernel**, and run cells from top to bottom. `deactivate` exits the environment in a terminal.

## Source files

Download January to `data/raw/fhvhv_tripdata_2025-01.parquet`:
https://d37ci6vzurychx.cloudfront.net/trip-data/fhvhv_tripdata_2025-01.parquet

The versioned `data/reference/taxi_zone_lookup.csv` is from:
https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv

Field dictionary:
https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_hvfhs.pdf

## Clean one month

Open `notebooks/02_process_trips.ipynb`, select the `.venv` kernel, set `MONTH = "2025-01"` in the first code cell, then run cells from top to bottom. For another month, download its raw file and change `MONTH`.

Both notebooks are self-contained; no Python scripts are required. Restart the kernel and run all cells in order for a reproducible run.

The processing notebook checks the required schema, reads only three columns with DuckDB, and writes Zstandard-compressed Parquet. It retains:

- `hvfhs_license_num`: HV0003 (Uber) or HV0005 (Lyft).
- `pickup_datetime`: non-null, within the requested month using an inclusive start and exclusive next-month boundary.
- `PULocationID`: a zone in the official lookup with one of the five NYC boroughs. Newark Airport and unknown zones are excluded.

Every rejected row is assigned to its first failing rule (company, timestamp, zone). Nulls fail the corresponding rule. The JSON report includes these counts, source SHA-256, source URL, sizes, policies, and saved-file validation. Existing output/report files are never overwritten automatically. A rerun reuses an existing output after checking the source hash and month, then validates its rows again.

No deduplication is performed: different trips can have identical values in these three columns. Timestamps retain their source values and have no timezone metadata; UTC conversion and DST interpretation are not implemented at this stage. No extra filters based on fare, mileage, or trip duration are applied.

## Build the modeling dataset

Run `notebooks/03_hourly_demand.ipynb` after cleaning. Set `MONTH` in its first code cell and run from top to bottom. January output: `data/processed/hourly_demand_2025-01.parquet`, 194,928 rows (262 zones × 744 hours), about 0.63 MiB. Quality report: `reports/hourly_demand_2025-01.json`.

| Column | Meaning |
| --- | --- |
| `zone_id` | NYC pickup zone; categorical model feature |
| `hour_start_utc` | Timezone-aware UTC hour; weather join key |
| `hour_start_local` | NYC wall-clock hour without timezone metadata |
| `hour` | Local hour, 0–23 |
| `day_of_week` | Monday=0 through Sunday=6 |
| `is_weekend` | Saturday or Sunday |
| `pickup_count` | Target: combined recorded Uber/Lyft pickups |
| `uber_pickup_count` | Optional Uber-specific target |
| `lyft_pickup_count` | Optional Lyft-specific target |

Do not use contemporaneous company counts to predict the combined target: they sum to it. Use chronological train/validation splits.

The notebook checks citywide hourly coverage, creates every valid zone-hour, and fills unobserved counts with zero assuming complete source reporting. This cannot establish full reporting by each provider/zone. It verifies unique keys, no nulls, nonnegative counts, exact overall/provider totals, and a Parquet round trip.

Source timestamps are interpreted as NYC local time and converted to UTC. The current pipeline excludes nonexistent spring-forward and ambiguous fall-back wall-clock hours and tracks the excluded pickups in the monthly reports.

## Weather join keys

The pipeline converts weather timestamps to timezone-aware UTC and joins citywide weather on `hour_start_utc` using at most one weather row per hour. The monthly reports record missing matches and measurements. January 1, 00:00 NYC corresponds to January 1, 05:00 UTC.

Historical observed weather supports retrospective analysis. Future operational predictions require weather forecasts available at prediction time.

## Storage and reproducibility

Process one month at a time. Raw and intermediate trip files are ignored by Git; final `hourly_demand_*.parquet` files are allowed; notebooks, small reference data, and quality reports can be versioned. January's final table is small enough to share directly with teammates. Keep raw data until you review the hourly report, then it can be removed and downloaded again from the recorded URL. Neither notebook deletes source files automatically.

## Initial seasonal sample

Start with January, April, July, and October 2025. These provide four spaced months across seasons, not full-year coverage or evidence about every month. None includes an NYC DST transition.

For each new month, download the matching TLC HVFHV file to `data/raw/`, set the same `MONTH` in notebooks 02 and 03, and restart/run each notebook in that order. Notebook 01 is optional exploration and currently January-specific. January, April, July, and October have all been run and validated.

Expected full-grid rows with 262 zones: April 188,640; July 194,928; October 194,928. Actual retained trip counts and reporting coverage must be checked separately for each file. Each hourly notebook writes a quality report and stops if a citywide hour has no pickups.

After the monthly hourly report passes and the final file plus reports are safely committed/backed up, the corresponding raw and intermediate trip files may be deleted manually to save space. Preserve the source URLs and hashes in reports. Rebuilding after deletion requires downloading the raw file again and rerunning notebooks 02 and 03. Review files before deleting; the pipeline never removes inputs automatically.

## Validated seasonal outputs

| Month | Zone-hours | Recorded pickups | Final Parquet bytes |
| --- | ---: | ---: | ---: |
| 2025-01 | 194,928 | 20,404,892 | 665,370 |
| 2025-04 | 188,640 | 19,753,137 | 644,090 |
| 2025-07 | 194,928 | 19,652,079 | 664,287 |
| 2025-10 | 194,928 | 21,307,867 | 674,975 |

All four files use the same schema and have no overlapping zone-hour keys. Total: 773,424 rows. Each month passed saved-file validation and citywide hourly coverage checks; zero filling still assumes complete reporting. Individual reports retain source hashes and exclusion counts.

## Generate shareable demand plots

Open `notebooks/04_explore_demand.ipynb` in VS Code, choose the `.venv` kernel, set `YEAR = 2025`, and restart/run all cells. The charts appear in the notebook and are also saved as PNGs.

The notebook automatically reads every available `hourly_demand_2025-MM.parquet` file. It works with the current four months and includes all 12 when validated outputs exist. It does not download or process raw trips. Change `YEAR` for another year.

Outputs are in [reports/figures/2025](reports/figures/2025/README.md): three PNG charts, the plotted CSV values, and a coverage JSON. These small files can be committed to GitHub. Re-running updates the figures for the available data. The charts explicitly label available months; unprocessed months are excluded, not treated as zeros.

![Average citywide pickups by hour](reports/figures/2025/pickups_by_hour.png)

Hourly and weekday plots show mean citywide pickups per observed hour. Zone rankings show mean pickups per zone-hour including zeros. Observed hours are weighted equally. All plots inherit the pipeline's reporting and time assumptions. Full-year processing follows the daylight-saving policy above.

## Weather: LCDv2 notebook and monthly joins

Run `notebooks/05_weather.ipynb` with `.venv`. Choose `STATION = "JFK"` (current default) or `"LGA"`. JFK input is `data/weather_raw/JFK_airport_weather.csv`; LaGuardia input: `data/weather_raw/LCD_USW00014732_2025.csv` (ignored by Git). It contains 13,208 LaGuardia records spanning January 1 through December 31, 2025. The notebook replaces the earlier ISD pipeline and regenerates its derived outputs.

New runs write station-tagged outputs such as `data/processed/weather_hourly_LGA_2025.parquet`, monthly `demand_weather_LGA_2025-MM.parquet` joins, and `reports/weather_LGA_2025.json`. The primary analysis uses the committed 2025 LaGuardia outputs with legacy filenames such as `demand_weather_2025-MM.parquet`.

| Demand month | Hours | Routine weather hours | Hours with temperature and precipitation |
| --- | ---: | ---: | ---: |
| January | 744 | 744 | 744 |
| April | 720 | 720 | 720 |
| July | 744 | 744 | 721 |
| October | 744 | 738 | 76 |

LaGuardia precipitation becomes sparse after August. The cross-year experiment scores every variant on the same rows with both measurements available. October contributes 76 of 744 hours, so its score describes that observed subset. Missing measurements remain unknown.

The notebook uses latest routine FM-15 reports per actual UTC hour. Explicit METAR UTC day/time in `REM` resolves inconsistent/duplicated CSV local labels; adjacent months are tested against the local date and differences over two hours fail. This handles repeated weather hours. The trip pipeline excludes ambiguous local hours before the join.

Columns added to demand: `observed_at_utc`, `temperature_c`, `precip_previous_60min_mm`, nullable `precip_trace`, `weather_available`, `weather_complete`. LCDv2 bulk values are already degrees Celsius and millimeters. Numeric-only parsing conservatively rejects flagged text. `T` is represented as 0 mm with a trace indicator. Precipitation is a preceding-60-minute observation proxy, not an exact calendar-hour total. Nothing is interpolated, and blank precipitation stays unknown.

One station represents all zones. Temperature is a routine instantaneous observation, not an hourly continuous average. Observed same-hour weather is appropriate for retrospective modeling, not forecasts available at the hour start. Do not sum these overlapping/proxy weather values to estimate annual precipitation.

Validation checks station/date range, explicit UTC recovery, unique weather keys, plausible nonnegative precipitation, many-to-one joins, unchanged demand row counts and target values, and saved Parquet round trips. The report includes source SHA-256, monthly missingness, and policies.

Source: https://www.ncei.noaa.gov/products/land-based-station/local-climatological-data

Format/units: https://www.ncei.noaa.gov/oa/local-climatological-data/v2/doc/lcdv2_DOCUMENTATION.pdf

### JFK comparison

JFK input `JFK_airport_weather.csv` is LCDv2 station USW00094789, with 12,977 records and January–December dates. The same notebook runs both stations via its `STATION` setting. New outputs include station names (`weather_hourly_JFK_2025.parquet`, `demand_weather_JFK_2025-MM.parquet`, `reports/weather_JFK_2025.json`). Earlier untagged weather files are LaGuardia, not JFK; avoid mixing stations accidentally.

| Month | JFK hours with temperature and precipitation | LGA hours with temperature and precipitation |
| --- | ---: | ---: |
| January | 627 / 744 | 744 / 744 |
| April | 720 / 720 | 720 / 720 |
| July | 742 / 744 | 721 / 744 |
| October | 98 / 744 | 76 / 744 |

JFK also has sparse October precipitation coverage and has fewer complete January hours than LaGuardia. The [primary notebook](notebook.ipynb) uses JFK in a sensitivity check. The source data establishes the coverage gap, and its cause is unknown.

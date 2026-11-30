"""Train 2024 pickup profiles and evaluate matching 2025 months."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MONTHS = ("01", "04", "07", "10")
KEY = ["zone_id", "day_of_week", "hour"]
TARGET = "pickup_count"


def load_month(year, month):
    name = f"hourly_demand_{year}-{month}"
    path = ROOT / "data" / "processed" / f"{name}.parquet"
    data = pd.read_parquet(path, columns=[*KEY, TARGET, "hour_start_utc", "hour_start_local"])
    if (data.isna().any().any()
        or data.duplicated(["zone_id", "hour_start_utc"]).any()
        or (data[TARGET] < 0).any()
        or not data["hour_start_local"].dt.strftime("%Y-%m").eq(f"{year}-{month}").all()):
        raise ValueError(f"Invalid demand data in {path.name}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--months", nargs="+", choices=MONTHS, default=MONTHS)
    parser.add_argument("--output", type=Path, help="Write the JSON results to this path")
    args = parser.parse_args()
    if len(set(args.months)) != len(args.months):
        parser.error("Months must be unique")

    train = {month: load_month(2024, month) for month in args.months}
    test = {month: load_month(2025, month) for month in args.months}
    if max(data.hour_start_utc.max() for data in train.values()) >= min(
        data.hour_start_utc.min() for data in test.values()
    ):
        raise ValueError("All training hours must precede the holdout")
    results = {}
    errors = []
    for month in sorted(test):
        zone_means = train[month].groupby("zone_id")[TARGET].mean()
        profiles = train[month].groupby(KEY)[TARGET].mean().rename("calendar_zone")
        scored = test[month].join(profiles, on=KEY, validate="many_to_one")
        scored["zone_mean"] = scored["zone_id"].map(zone_means)
        predictions = scored[["zone_mean", "calendar_zone"]]
        if predictions.isna().any().any():
            raise ValueError(f"Unseen zone or calendar group in 2025-{month}")
        error = predictions.sub(scored[TARGET], axis=0).to_numpy()
        errors.append(error)
        results[month] = {
            "train_rows": len(train[month]),
            "test_rows": len(scored),
            "zone_mean_mae": float(np.abs(error[:, 0]).mean()),
            "calendar_zone_mae": float(np.abs(error[:, 1]).mean()),
            "calendar_zone_rmse": float(np.sqrt(np.square(error[:, 1]).mean())),
        }

    combined = np.concatenate(errors)
    summary = {
        "train_year": 2024,
        "test_year": 2025,
        "months": results,
        "train_rows": sum(map(len, train.values())),
        "test_rows": len(combined),
        "zone_mean_mae": float(np.abs(combined[:, 0]).mean()),
        "calendar_zone_mae": float(np.abs(combined[:, 1]).mean()),
        "calendar_zone_rmse": float(np.sqrt(np.square(combined[:, 1]).mean())),
    }
    output = json.dumps(summary, indent=2) + "\n"
    if args.output:
        args.output.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()

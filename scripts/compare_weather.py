"""Compare January-trained pickup models on April 2025 LaGuardia data."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
GROUP = ["zone_id", "day_of_week", "hour"]
TARGET = "pickup_count"
WEATHER = ["temperature_c", "precip_previous_60min_mm"]


def load_month(month):
    path = ROOT / "data" / "processed" / f"demand_weather_2025-{month}.parquet"
    data = pd.read_parquet(path)
    if data.duplicated(["zone_id", "hour_start_utc"]).any():
        raise ValueError(f"Duplicate zone-hours in {path.name}")
    if not data.weather_complete.all() or data[GROUP + [TARGET] + WEATHER].isna().any().any():
        raise ValueError(f"Missing model inputs in {path.name}")
    return data


def predict(train, test):
    if train.hour_start_utc.max() >= test.hour_start_utc.min():
        raise ValueError("Training must precede testing")

    # Both models use a separate intercept for each zone, weekday, and hour
    # combination. Centering within those groups lets us fit just two slopes.
    columns = [TARGET] + WEATHER
    profiles = train.groupby(GROUP)[columns].mean().add_suffix("_mean")
    fitted = train.join(profiles, on=GROUP, validate="many_to_one")
    centered_weather = (
        fitted[WEATHER].to_numpy(dtype=float)
        - fitted[[f"{col}_mean" for col in WEATHER]].to_numpy(dtype=float)
    )
    centered_target = fitted[TARGET] - fitted[f"{TARGET}_mean"]
    slopes, _, rank, _ = np.linalg.lstsq(centered_weather, centered_target, rcond=None)
    if rank != len(WEATHER):
        raise ValueError("Training weather features are rank deficient")

    scored = test.join(profiles, on=GROUP, validate="many_to_one")
    if scored[f"{TARGET}_mean"].isna().any():
        raise ValueError("The test data contains calendar groups absent from training")
    baseline = scored[f"{TARGET}_mean"].to_numpy(dtype=float)
    weather_delta = (
        scored[WEATHER].to_numpy(dtype=float)
        - scored[[f"{col}_mean" for col in WEATHER]].to_numpy(dtype=float)
    ) @ slopes

    return baseline, np.maximum(baseline + weather_delta, 0), slopes


def main():
    train = load_month("01")
    test = load_month("04")
    baseline, weather, slopes = predict(train, test)
    actual = test[TARGET].to_numpy(dtype=float)
    print(f"Training rows: {len(train):,} | Held-out rows: {len(test):,}")
    print(f"{'Model':<26} {'MAE':>8} {'RMSE':>10}")
    for label, predicted in [
        ("Calendar + zone", baseline),
        ("Calendar + zone + weather", weather),
    ]:
        error = predicted - actual
        print(f"{label:<26} {np.abs(error).mean():>8.4f} {np.sqrt(np.mean(error**2)):>10.4f}")
    print(f"Weather slopes (temperature, precipitation): {slopes}")


if __name__ == "__main__":
    main()

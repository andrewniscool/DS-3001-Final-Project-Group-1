"""Compare calendar and weather models on matching months in 2024 and 2025."""

import argparse
import json

import numpy as np
import pandas as pd

from compare_weather import GROUP, ROOT, TARGET, WEATHER, predict


MONTHS = {"01": "January", "04": "April", "07": "July", "10": "October"}


def load_year(year, months):
    processed = ROOT / "data" / "processed"
    frames = []
    for number in months:
        station_prefix = "LGA_" if year == 2024 else ""
        path = processed / f"demand_weather_{station_prefix}{year}-{number}.parquet"
        data = pd.read_parquet(path)
        if data.duplicated(["zone_id", "hour_start_utc"]).any():
            raise ValueError(f"Duplicate zone-hours in {path.name}")
        frames.append(data.assign(month=number))
    full = pd.concat(frames, ignore_index=True)
    complete = full.dropna(subset=WEATHER).copy()
    if complete[GROUP + [TARGET, "hour_start_utc"]].isna().any().any():
        raise ValueError(f"Missing required pickup data in {year}")
    return full, complete


def summarize(frame):
    return {
        "rows": len(frame),
        "calendar_mae": float(frame["calendar_error"].mean()),
        "weather_mae": float(frame["weather_error"].mean()),
    }


def plot(results, name, four_month_scores=None):
    import matplotlib.pyplot as plt

    full_year = len(results["train_months"]) == 12
    if full_year:
        values = [four_month_scores, results["overall"]]
        labels = ["4 months of 2024", "12 months of 2024"]
        title = "Full-year training lowered pickup prediction error"
    else:
        values = [results["by_month"][month] for month in MONTHS.values()]
        labels = [
            f"{month}\n{value['hours']} of {value['available_hours']} hours"
            for month, value in zip(MONTHS.values(), values)
        ]
        values.append(results["overall"])
        labels.append("Overall")
        title = "2025 NYC pickup predictions after four-month 2024 training"
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.5, 4.4), layout="constrained")
    for offset, key, label, color in [
        (-0.18, "calendar_mae", "Calendar + zone", "#64748b"),
        (0.18, "weather_mae", "Calendar + zone + weather", "#00796b"),
    ]:
        bars = ax.bar(x + offset, [v[key] for v in values], width=0.34, label=label, color=color)
        ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.set_xticks(x, labels)
    ax.set_ylabel("MAE (pickups per zone-hour)")
    ax.set_title(title, loc="left", pad=12)
    if full_year:
        ax.set_xlabel(f"Both training windows evaluated on the same {results['overall']['rows']:,} 2025 zone-hours")
    ax.set_ylim(0, max(max(v["calendar_mae"], v["weather_mae"]) for v in values) * 1.35)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", frameon=False)
    output = ROOT / "reports" / "figures" / f"{name}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-year", action="store_true", help="Train on all twelve 2024 months")
    args = parser.parse_args()
    training_months = [f"{month:02d}" for month in range(1, 13)] if args.full_year else list(MONTHS)
    all_train, train = load_year(2024, training_months)
    all_test, test = load_year(2025, MONTHS)
    baseline, weather, _ = predict(train, test)
    actual = test[TARGET].to_numpy(dtype=float)
    scored = test.assign(
        calendar_error=np.abs(baseline - actual),
        weather_error=np.abs(weather - actual),
    )
    results = {
        "train_year": 2024,
        "test_year": 2025,
        "train_months": training_months,
        "train_rows_before_weather_filter": len(all_train),
        "station": "LaGuardia",
        "train_rows": len(train),
        "train_rows_excluded_missing_weather": len(all_train) - len(train),
        "test_rows_excluded_missing_weather": len(all_test) - len(test),
        "by_month": {
            month: {
                **summarize(scored[scored.month.eq(number)]),
                "available_rows": int(all_test.month.eq(number).sum()),
                "hours": int(scored.loc[scored.month.eq(number), "hour_start_utc"].nunique()),
                "available_hours": int(all_test.loc[all_test.month.eq(number), "hour_start_utc"].nunique()),
            }
            for number, month in MONTHS.items()
        },
        "overall": summarize(scored),
    }
    suffix = "_full_year" if args.full_year else ""
    four_month_scores = None
    if args.full_year:
        sampled_train = train[train.month.isin(MONTHS)]
        sampled_baseline, sampled_weather, _ = predict(sampled_train, test)
        four_month_scores = {
            "calendar_mae": float(np.abs(sampled_baseline - actual).mean()),
            "weather_mae": float(np.abs(sampled_weather - actual).mean()),
        }
        results["four_month_reference"] = four_month_scores
    output = json.dumps(results, indent=2) + "\n"
    (ROOT / "reports" / f"cross_year_weather_2024_2025{suffix}.json").write_text(output)
    print(output, end="")
    plot(results, f"cross_year_weather_mae{suffix}", four_month_scores)


if __name__ == "__main__":
    main()

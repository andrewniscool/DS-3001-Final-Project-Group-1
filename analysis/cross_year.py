"""Compare weather multipliers on a fixed 2024-to-2025 holdout."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import modeling as M

MONTHS = ("01", "04", "07", "10")
MODELS = {
    "baseline": "Calendar + zone",
    "P": "Rainfall only",
    "T": "Temperature only",
    "TP": "Rainfall + temperature",
}


def load_year(root, year, months):
    prefix = "LGA_" if year == 2024 else ""
    frames = []
    for month in months:
        path = root / "data" / "processed" / f"demand_weather_{prefix}{year}-{month}.parquet"
        frame = pd.read_parquet(
            path, columns=[*M.W0, M.Y, "hour_start_utc", "temperature_c", "precip_previous_60min_mm"]
        ).rename(columns={"precip_previous_60min_mm": "precip_mm"})
        if frame.duplicated(["zone_id", "hour_start_utc"]).any():
            raise ValueError(f"Duplicate zone-hours in {path.name}")
        frames.append(frame.assign(month=month))
    return pd.concat(frames, ignore_index=True)


def evaluate(train, test):
    baseline = M.baselines(train, test)["zhd"]
    predictions = {"baseline": baseline, **M.weather_adjustments(train, test, baseline, ("P", "T", "TP"))}
    errors = pd.DataFrame(
        {model: np.abs(test[M.Y].to_numpy() - predictions[model]) for model in MODELS},
        index=test.index,
    )
    return {
        "training_rows": len(train),
        "overall_mae": errors.mean().to_dict(),
        "monthly_mae": errors.groupby(test.month).mean().to_dict(orient="index"),
    }


def save_chart(results, path):
    fig, ax = plt.subplots(figsize=(9.6, 4.8), layout="constrained")
    colors = ["#64748b", "#00796b", "#4467a3", "#8b5a91"]
    x = np.arange(2)
    for i, (key, label) in enumerate(MODELS.items()):
        values = [results["training"][size]["overall_mae"][key] for size in ("4 months", "12 months")]
        bars = ax.bar(x + (i - 1.5) * 0.19, values, width=0.17, color=colors[i], label=label)
        ax.bar_label(bars, fmt="%.2f", fontsize=9, padding=3)
    ax.set_xticks(x, ["4 months of 2024", "12 months of 2024"])
    ax.set_ylabel("MAE (pickups per zone-hour)")
    ax.set_xlabel(f"All models evaluated on the same {results['test_rows']:,} zone-hours in 2025")
    ax.set_title("Pickup prediction error by training window and weather inputs", loc="left", pad=13)
    ax.set_ylim(0, 23)
    ax.legend(ncol=2, frameon=False, loc="upper right")
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def run(root):
    """Write and return results. All variants use the same weather-complete rows."""
    root = Path(root)
    train_all = load_year(root, 2024, [f"{month:02d}" for month in range(1, 13)])
    test_all = load_year(root, 2025, MONTHS)
    train = train_all.dropna(subset=["temperature_c", "precip_mm"])
    test = test_all.dropna(subset=["temperature_c", "precip_mm"])
    if train.hour_start_utc.max() >= test.hour_start_utc.min():
        raise ValueError("Training hours must precede test hours")
    results = {
        "train_year": 2024,
        "test_year": 2025,
        "test_rows": len(test),
        "test_coverage": {
            month: {
                "scored_hours": int(test.loc[test.month.eq(month), "hour_start_utc"].nunique()),
                "available_hours": int(test_all.loc[test_all.month.eq(month), "hour_start_utc"].nunique()),
            }
            for month in MONTHS
        },
        "training": {
            "4 months": evaluate(train[train.month.isin(MONTHS)], test),
            "12 months": evaluate(train, test),
        },
    }
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    chart = root / "reports" / "figures" / "cross_year_weather_variants.png"
    chart.parent.mkdir(parents=True, exist_ok=True)
    save_chart(results, chart)
    (results_dir / "cross_year_weather_variants.json").write_text(json.dumps(results, indent=2) + "\n")
    return results, chart


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[1])

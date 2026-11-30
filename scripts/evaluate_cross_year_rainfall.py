"""Test the template repo's rainfall-adjusted baseline on a later year."""

import json
from time import perf_counter

import numpy as np
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from compare_weather import GROUP, ROOT, TARGET, WEATHER, predict
from evaluate_cross_year_weather import MONTHS, load_year


def rain_features(frame):
    precipitation = frame[WEATHER[1]].to_numpy(dtype=float)
    return np.column_stack((precipitation > 0, np.minimum(precipitation, 5.0)))


def rainfall_prediction(train, test, baseline):
    """Mirror analysis.modeling.add_adjusted(variant="P") for a fixed split."""
    groups = train.groupby(GROUP)[TARGET]
    sums, counts = groups.transform("sum"), groups.transform("count")
    zone_mean = train.groupby("zone_id")[TARGET].transform("mean")
    leave_one_out = np.where(
        counts > 1, (sums - train[TARGET]) / (counts - 1).clip(lower=1), zone_mean
    )
    exposure = np.maximum(leave_one_out, 0.1)
    model = make_pipeline(StandardScaler(), PoissonRegressor(alpha=1e-6, max_iter=300))
    model.fit(
        rain_features(train),
        train[TARGET].to_numpy(dtype=float) / exposure,
        poissonregressor__sample_weight=exposure,
    )
    return baseline * model.predict(rain_features(test))


def plot(overall, path):
    import matplotlib.pyplot as plt

    labels = ["Calendar + zone", "Additive weather", "Rainfall multiplier"]
    scores = list(overall.values())
    fig, ax = plt.subplots(figsize=(8.5, 3.6), layout="constrained")
    bars = ax.barh(labels, scores, color=["#64748b", "#47728a", "#00796b"], height=0.55)
    ax.bar_label(bars, fmt="%.2f", padding=5)
    ax.invert_yaxis()
    ax.set_xlim(0, max(scores) * 1.15)
    ax.set_xlabel("Mean absolute error (pickups per zone-hour)")
    ax.set_title("Models trained on all 12 months of 2024", loc="left", pad=10)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    started = perf_counter()
    training_months = [f"{month:02d}" for month in range(1, 13)]
    _, train = load_year(2024, training_months)
    _, test = load_year(2025, MONTHS)
    baseline, additive_weather, _ = predict(train, test)
    rain_started = perf_counter()
    rainfall = rainfall_prediction(train, test, baseline)
    rain_seconds = perf_counter() - rain_started

    actual = test[TARGET].to_numpy(dtype=float)
    errors = {
        "calendar_zone": np.abs(baseline - actual),
        "additive_weather": np.abs(additive_weather - actual),
        "rainfall_multiplier": np.abs(rainfall - actual),
    }
    results = {
        "training_year": 2024,
        "training_months": training_months,
        "test_year": 2025,
        "train_rows": len(train),
        "test_rows": len(test),
        "overall_mae": {key: float(error.mean()) for key, error in errors.items()},
        "monthly_mae": {
            month: {key: float(error[test.month.eq(number)].mean()) for key, error in errors.items()}
            for number, month in MONTHS.items()
        },
    }
    output = json.dumps(results, indent=2) + "\n"
    reports = ROOT / "reports"
    chart = reports / "figures/cross_year_rainfall_mae.png"
    chart.parent.mkdir(parents=True, exist_ok=True)
    plot(results["overall_mae"], chart)
    (reports / "cross_year_rainfall_2024_2025.json").write_text(output)
    print(output, end="")
    print(f"Rainfall fit and prediction: {rain_seconds:.2f}s")
    print(f"Total runtime: {perf_counter() - started:.2f}s")


if __name__ == "__main__":
    main()

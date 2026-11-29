
import sys
sys.path.insert(0, "src")

from pathlib import Path

import joblib
import pandas as pd


FEATURES = [
    "drivers_nearby",
    "distance_to_driver_km",
    "hour",
    "rain_mm",
    "surge",
    "road_closures",
    "car_type",
    "zone"
]


def predict_holdout():

    # Load original training data for reference cleaning values.
    train = pd.read_csv("data/raw/train.csv").drop_duplicates()

    # Load holdout data.
    holdout = pd.read_csv("data/raw/holdout_features.csv")

    # Preserve record IDs separately.
    record_ids = holdout["record_id"].copy()

    # Apply the same Tech Park unit correction as training.
    holdout.loc[
        holdout["zone"] == "Tech Park",
        "distance_to_driver_km"
    ] /= 1000

    # Calculate reference medians using original training data.
    surge_median = train.loc[
        train["surge"] != 9999, "surge"
    ].median()

    stuck = (
        (train["date"] >= "2026-03-09") &
        (train["date"] <= "2026-03-23")
    )

    drivers_median = train.loc[
        ~stuck, "drivers_nearby"
    ].median()

    # Apply reference-based corrections if needed.
    holdout.loc[
        holdout["surge"] == 9999, "surge"
    ] = surge_median

    holdout_stuck = (
        (holdout["date"] >= "2026-03-09") &
        (holdout["date"] <= "2026-03-23")
    )

    holdout.loc[
        holdout_stuck, "drivers_nearby"
    ] = drivers_median

    # Load the promoted v2 model.
    model = joblib.load("models/model.joblib")

    # Generate predictions.
    predictions = model.predict(holdout[FEATURES])

    # Build the required output.
    output = pd.DataFrame({
        "record_id": record_ids,
        "prediction": predictions
    })

    # Save predictions.
    Path("predictions").mkdir(exist_ok=True)

    output.to_csv(
        "predictions/holdout_predictions.csv",
        index=False
    )

    # Validation checks.
    assert len(output) == len(holdout)
    assert output["record_id"].equals(record_ids)
    assert output["prediction"].notna().all()
    assert list(output.columns) == ["record_id", "prediction"]

    print("HOLDOUT PREDICTIONS GENERATED")
    print("Total predictions:", len(output))
    print("Missing predictions:", output["prediction"].isna().sum())
    print("Unique record IDs:", output["record_id"].nunique())
    print("\nPrediction summary:")
    print(output["prediction"].describe())
    print("\nSaved to predictions/holdout_predictions.csv")


if __name__ == "__main__":
    predict_holdout()


import hashlib
import sys
from pathlib import Path

sys.path.insert(0, "src")

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from mlflow.tracking import MlflowClient
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from mp116.clean import clean_train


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

TARGET = "pickup_eta_min"
MODEL_NAME = "mp116-pickup-model"
EXPERIMENT_NAME = "mp116-pickup-eta"


def build_model():
    return make_pipeline(
        make_column_transformer(
            (OneHotEncoder(), ["car_type", "zone"]),
            remainder="passthrough"
        ),
        RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            random_state=42
        )
    )


def compare_and_register():
    # Read and clean datasets.
    train = clean_train(pd.read_csv("data/raw/train.csv"))
    later = clean_train(pd.read_csv("data/raw/later.csv"))

    # Sort later data chronologically.
    later = later.sort_values(
        "date", kind="stable"
    ).reset_index(drop=True)

    # First 70% for training, final 30% for checking.
    split_index = int(len(later) * 0.70)

    later_train = later.iloc[:split_index]
    check = later.iloc[split_index:]

    # Build v2 training data.
    v2_train = pd.concat(
        [train, later_train],
        ignore_index=True
    )

    # Load existing v1 champion.
    client = MlflowClient()
    v1 = joblib.load("models/model.joblib")

    # Train v2.
    v2 = build_model()
    v2.fit(v2_train[FEATURES], v2_train[TARGET])

    # Compare both models on the same check set.
    y_true = check[TARGET]

    v1_mae = mean_absolute_error(
        y_true, v1.predict(check[FEATURES])
    )

    v2_mae = mean_absolute_error(
        y_true, v2.predict(check[FEATURES])
    )

    improvement = ((v1_mae - v2_mae) / v1_mae) * 100

    print("V1 check MAE:", v1_mae)
    print("V2 check MAE:", v2_mae)
    print("Improvement:", improvement, "%")

    # Apply the assignment's 10% promotion rule.
    if v2_mae > 0.90 * v1_mae:
        print("Decision: KEEP V1")
        return

    # Fingerprint of the original raw training file.
    data_sha256 = hashlib.sha256(
        Path("data/raw/train.csv").read_bytes()
    ).hexdigest()

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)

    # Record v2 training and evaluation in MLflow.
    with mlflow.start_run(run_name="stage4-retrain-v2") as run:
        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_param("n_estimators", 200)
        mlflow.log_param("max_depth", 12)
        mlflow.log_param("random_state", 42)
        mlflow.log_param("later_train_rows", len(later_train))
        mlflow.log_param("check_rows", len(check))

        mlflow.log_metric("mae_v1_check", v1_mae)
        mlflow.log_metric("mae_v2_check", v2_mae)
        mlflow.log_metric("improvement_percent", improvement)

        mlflow.sklearn.log_model(
            v2,
            name="model",
            serialization_format="cloudpickle"
        )

        run_id = run.info.run_id

    # Register v2 as a new model version.
    model_uri = f"runs:/{run_id}/model"

    registered = mlflow.register_model(
        model_uri=model_uri,
        name=MODEL_NAME
    )

    # Promote v2 to champion.
    client.set_registered_model_alias(
        MODEL_NAME,
        "champion",
        registered.version
    )

    # Save promoted model for the FastAPI application.
    Path("models").mkdir(exist_ok=True)
    joblib.dump(v2, "models/model.joblib")

    print("\nV2 REGISTERED SUCCESSFULLY")
    print("Run ID:", run_id)
    print("Model version:", registered.version)
    print("Champion alias: v", registered.version, sep="")
    print("Saved to models/model.joblib")


if __name__ == "__main__":
    compare_and_register()

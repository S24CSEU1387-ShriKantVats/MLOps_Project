import hashlib
import joblib
import mlflow
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from clean import clean_train

params = yaml.safe_load(open("params.yaml"))
sha = hashlib.sha256(open("data/raw/train.csv", "rb").read()).hexdigest()

df = clean_train(pd.read_csv("data/raw/train.csv"))
X = df[["drivers_nearby", "distance_to_driver_km", "hour", "rain_mm", "surge", "road_closures", "car_type", "zone"]]
y = df["pickup_eta_min"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment(params["mlflow"]["experiment_name"])

best_mae = 999
for setting in params["runs"]:
    with mlflow.start_run() as run:
        model = make_pipeline(
            make_column_transformer((OneHotEncoder(), ["car_type", "zone"]), remainder="passthrough"),
            RandomForestRegressor(n_estimators=setting["n_estimators"], max_depth=setting["max_depth"], random_state=42),
        )
        model.fit(X_train, y_train)
        mae = mean_absolute_error(y_test, model.predict(X_test))

        mlflow.log_param("data_sha256", sha)
        mlflow.log_metric("mae_val", mae)
        mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle")

        if mae < best_mae:
            best_mae = mae
            best_run_id = run.info.run_id
            best_model = model

name = params["mlflow"]["model_name"]
version = mlflow.register_model(f"runs:/{best_run_id}/model", name).version
MlflowClient().set_registered_model_alias(name, "champion", version)
joblib.dump(best_model, "models/model.joblib")

print(best_run_id)
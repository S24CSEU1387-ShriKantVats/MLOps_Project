import pandas as pd

train = pd.read_csv("data/raw/train.csv")
holdout = pd.read_csv("data/raw/holdout_features.csv")


def check_leaking_column():
    print(train["actual_pickup_after_min"].corr(train["pickup_eta_min"]))
    print("in holdout?", "actual_pickup_after_min" in holdout.columns)


def check_unit_mixup():
    print(train.groupby("zone")["distance_to_driver_km"].agg(["min", "mean", "max"]))


def check_sentinel_value():
    print(train["surge"].value_counts().head())
    print(train["surge"].max())


def check_duplicate_rows():
    print(train.duplicated().sum())


def check_stuck_sensor():
    print(train["drivers_nearby"].value_counts().head(3))
    days = train.drop_duplicates().groupby("date")["drivers_nearby"].agg(["nunique", "first"])
    print(days[days["nunique"] == 1])
    
def check_target_typos():
    print(train["pickup_eta_min"].sort_values().tail(10))
    print("median:", train["pickup_eta_min"].median())
    print("count above 100:", (train["pickup_eta_min"] > 100).sum())

def check_spelling_variants():
    print(train["car_type"].value_counts())
    print(train["zone"].value_counts())


if __name__ == "__main__":
    check_leaking_column()
    check_unit_mixup()
    check_sentinel_value()
    check_duplicate_rows()
    check_stuck_sensor()
    check_target_typos()
    check_spelling_variants()

###############################################################################################################

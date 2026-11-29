import pandas as pd


def clean_train(df): 
    df = df.drop_duplicates()
 
    df.loc[df["zone"] == "Tech Park", "distance_to_driver_km"] = df["distance_to_driver_km"] / 1000
 
    surge_median = df.loc[df["surge"] != 9999, "surge"].median()
    df.loc[df["surge"] == 9999, "surge"] = surge_median
 
    stuck = (df["date"] >= "2026-03-09") & (df["date"] <= "2026-03-23")
    drivers_median = df.loc[~stuck, "drivers_nearby"].median()
    df.loc[stuck, "drivers_nearby"] = drivers_median
 
    df = df.drop(columns=["actual_pickup_after_min"])

    return df


if __name__ == "__main__":
    train = pd.read_csv("data/raw/train.csv")
    clean = clean_train(train)
    print(clean.shape)
    print(clean["distance_to_driver_km"].max())
    print(clean["surge"].max())
    print(clean.columns.tolist())
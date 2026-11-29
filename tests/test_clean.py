import pandas as pd

from mp116.clean import clean_train


def make_data():
    rows = [
        ["R1", "2026-01-01", 10, 2.0, 8, 5.0, 1.5, 2, "mini", "Airport", 15.0, 15.0],
        ["R2", "2026-01-02", 12, 3.0, 9, 0.0, 2.0, 1, "sedan", "Old City", 16.0, 16.0],
        ["R3", "2026-01-03", 14, 4000.0, 10, 1.0, 9999.0, 3, "auto", "Tech Park", 17.0, 17.0],
        ["R4", "2026-03-10", 8, 1.0, 11, 2.0, 1.0, 2, "mini", "Airport", 14.0, 14.0],
        ["R1", "2026-01-01", 10, 2.0, 8, 5.0, 1.5, 2, "mini", "Airport", 15.0, 15.0],
    ]
    cols = ["record_id", "date", "drivers_nearby", "distance_to_driver_km", "hour", "rain_mm",
            "surge", "road_closures", "car_type", "zone", "actual_pickup_after_min", "pickup_eta_min"]
    return pd.DataFrame(rows, columns=cols)


def test_duplicates_removed():
    assert len(clean_train(make_data())) == 4


def test_tech_park_distance_in_km():
    clean = clean_train(make_data())
    assert clean[clean["zone"] == "Tech Park"]["distance_to_driver_km"].iloc[0] == 4.0


def test_sentinel_and_stuck_value_replaced():
    clean = clean_train(make_data())
    assert 9999 not in clean["surge"].values
    assert clean[clean["record_id"] == "R4"]["drivers_nearby"].iloc[0] == 12


def test_leaking_column_dropped():
    assert "actual_pickup_after_min" not in clean_train(make_data()).columns
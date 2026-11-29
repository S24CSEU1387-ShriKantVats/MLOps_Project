from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

SAMPLE = {
    "drivers_nearby": 20,
    "distance_to_driver_km": 3.5,
    "hour": 9,
    "rain_mm": 10,
    "surge": 1.5,
    "road_closures": 2,
    "car_type": "mini",
    "zone": "Airport",
}


def test_predict_via_testclient():
    response = client.post("/predict", json=SAMPLE)
    assert response.status_code == 200
    body = response.json()
    assert "prediction" in body
    assert 5 <= body["prediction"] <= 50


def test_predict_rejects_high_rain():
    bad = {**SAMPLE, "rain_mm": 95}
    assert client.post("/predict", json=bad).status_code == 422


def test_predict_rejects_negative_distance():
    bad = {**SAMPLE, "distance_to_driver_km": -1}
    assert client.post("/predict", json=bad).status_code == 422
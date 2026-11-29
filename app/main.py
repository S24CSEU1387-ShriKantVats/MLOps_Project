import json
import logging
import sys

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field


class JsonFormatter(logging.Formatter):
    def format(self, record):
        line = {"level": record.levelname, "message": record.getMessage()}
        line.update(getattr(record, "data", {}))
        return json.dumps(line)


handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(JsonFormatter())
logger = logging.getLogger("mp116-api")
logger.addHandler(handler)
logger.setLevel(logging.INFO)

app = FastAPI()
model = joblib.load("models/model.joblib")


class Booking(BaseModel):
    drivers_nearby: int
    distance_to_driver_km: float = Field(..., ge=0)
    hour: int
    rain_mm: float = Field(..., le=90)
    surge: float
    road_closures: int
    car_type: str
    zone: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(booking: Booking):
    data = booking.model_dump()
    prediction = float(model.predict(pd.DataFrame([data]))[0])
    logger.info("prediction", extra={"data": {"prediction": prediction, **data}})
    return {"prediction": prediction}
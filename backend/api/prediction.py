from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from backend.services import quick_service

router = APIRouter(tags=["prediction"])


class QuickPredictRequest(BaseModel):
    flights: int = Field(..., ge=1, le=5000, description="Flights since last overhaul")
    hours: float = Field(..., gt=0, le=1_000_000, description="Operating hours since last overhaul")
    temperature: float = Field(..., ge=-100, le=3000, description="Turbine outlet temperature (T50)")
    unit: Literal["C", "F"] = "C"
    critical: int = Field(30, ge=1, le=500)
    warning: int = Field(60, ge=2, le=1000)


@router.get("/predict/meta")
def predict_meta():
    """Calibration ranges, default inputs, accuracy table and a sample of training points."""
    return quick_service.get_meta()


@router.post("/predict")
def predict(body: QuickPredictRequest):
    """Quick estimate of remaining flights/hours with a 10%-90% range (flights + temperature)."""
    return quick_service.predict(body.flights, body.hours, body.temperature, body.unit,
                                 body.critical, body.warning)

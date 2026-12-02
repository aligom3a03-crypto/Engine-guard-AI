from fastapi import APIRouter, HTTPException, Query

from backend.services import data_service as ds
from backend.services import fleet_service

router = APIRouter(tags=["fleet"])


@router.get("/models")
def models():
    return {"models": ds.available_models()}


@router.get("/fleet")
def fleet(
    model: str | None = Query(None, description="central or fedavg (default: first available)"),
    critical: int = Query(30, ge=1, le=500, description="Critical if predicted RUL <= this (cycles)"),
    warning: int = Query(60, ge=2, le=1000, description="Warning if predicted RUL <= this (cycles)"),
):
    return fleet_service.get_fleet(model, critical, warning)


@router.get("/engine/{engine_id}")
def engine(
    engine_id: int,
    model: str | None = None,
    critical: int = Query(30, ge=1, le=500),
    warning: int = Query(60, ge=2, le=1000),
):
    try:
        return fleet_service.get_engine(engine_id, model, critical, warning)
    except LookupError as err:
        raise HTTPException(status_code=404, detail=str(err)) from err

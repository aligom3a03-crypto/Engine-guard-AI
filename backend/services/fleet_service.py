"""Fleet monitoring: severity classification and per-engine details from the stored predictions."""
from __future__ import annotations

from typing import Any

import numpy as np

from backend import config
from backend.services import data_service as ds


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def cmapss_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """C-MAPSS scoring function: late predictions are penalised more than early ones."""
    d = y_pred - y_true
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def normalize_thresholds(critical: int, warning: int) -> tuple[int, int]:
    return int(critical), max(int(warning), int(critical) + 1)


def classify(rul: np.ndarray, critical: int, warning: int) -> np.ndarray:
    return np.where(rul <= critical, "critical", np.where(rul <= warning, "warning", "ok"))


def resolve_model(model: str | None) -> str:
    models = ds.available_models()
    if not models:
        raise ds.DataNotAvailable("No predictions found (data/predictions.npz). Run prepare_deploy.py first.")
    if model is None:
        return models[0]
    if model not in models:
        raise ds.DataNotAvailable(f"Model '{model}' is not available. Available: {', '.join(models)}.")
    return model


def get_fleet(model: str | None, critical: int, warning: int) -> dict[str, Any]:
    critical, warning = normalize_thresholds(critical, warning)
    model = resolve_model(model)
    _, y, _ = ds.load_test()
    pred = ds.load_predictions(model)
    if len(pred) != len(y):
        raise ds.DataNotAvailable("Predictions and test labels have different lengths.")
    status = classify(pred, critical, warning)
    engines = [
        {
            "engine": i + 1,
            "predicted_rul": round(float(pred[i]), 1),
            "actual_rul": round(float(y[i]), 1),
            "error": round(float(pred[i] - y[i]), 1),
            "status": str(status[i]),
        }
        for i in range(len(pred))
    ]
    return {
        "model": model,
        "available_models": ds.available_models(),
        "thresholds": {"critical": critical, "warning": warning},
        "rul_cap": config.RUL_CAP,
        "summary": {
            "engines": len(pred),
            "critical": int((status == "critical").sum()),
            "warning": int((status == "warning").sum()),
            "ok": int((status == "ok").sum()),
            "mean_predicted_rul": round(float(pred.mean()), 1),
            "rmse": rmse(y, pred),
            "score": cmapss_score(y, pred),
        },
        "engines": engines,
    }


def get_engine(engine_id: int, model: str | None, critical: int, warning: int) -> dict[str, Any]:
    fleet = get_fleet(model, critical, warning)
    if not 1 <= engine_id <= len(fleet["engines"]):
        raise LookupError(f"Engine {engine_id} does not exist (1 to {len(fleet['engines'])}).")
    X, _, features = ds.load_test()
    window = X[engine_id - 1]                          # [steps, sensors]: last recorded cycles
    return {
        "model": fleet["model"],
        "thresholds": fleet["thresholds"],
        "rul_cap": fleet["rul_cap"],
        "engine": fleet["engines"][engine_id - 1],
        "features": features,
        "steps": list(range(-len(window) + 1, 1)),     # 0 = latest recorded cycle
        "window": np.round(window, 4).tolist(),
        "fleet_mean": np.round(X.mean(axis=0), 4).tolist(),
    }

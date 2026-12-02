"""Quick estimator: remaining flights/hours from flights flown and turbine temperature.

Uses the lookup table exported by `ml/train_quick_model.py` + `scripts/prepare_deploy.py`
(10%/50%/90% quantile predictions of a monotonic gradient-boosting model on a fine grid).
Operating hours are NOT a model input (the C-MAPSS data has no hours); they are only used to convert
remaining flights into remaining hours with the engine's own average hours per flight.
"""
from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

import numpy as np

from backend import config
from backend.services import data_service as ds
from backend.services import fleet_service as fs

SAMPLE_POINTS = 1200


@lru_cache(maxsize=1)
def _load() -> dict[str, Any]:
    path = config.QUICK_GRID_FILE
    if not path.exists():
        raise ds.DataNotAvailable("Quick estimator table not found (models/quick_grid.npz).")
    g = np.load(path, allow_pickle=False)
    return {
        "meta": json.loads(str(g["meta_json"])),
        "flights": g["flights"].astype(float),
        "temps": g["temps"].astype(float),
        "q10": g["q10"].astype(float),
        "q50": g["q50"].astype(float),
        "q90": g["q90"].astype(float),
        "sample": {"cycle": g["s_cycle"].astype(float), "temp_c": g["s_temp_c"].astype(float),
                   "rul": g["s_rul"].astype(float)},
    }


def estimate(flights: np.ndarray, temp_c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nearest-grid lookup (the grid is 1 flight x 0.1 C, matching the model to ~0.04 flights)."""
    t = _load()
    fl, tp = t["flights"], t["temps"]
    i = np.clip(np.round((np.atleast_1d(flights).astype(float) - fl[0]) / (fl[1] - fl[0])).astype(int), 0, len(fl) - 1)
    j = np.clip(np.round((np.atleast_1d(temp_c).astype(float) - tp[0]) / (tp[1] - tp[0])).astype(int), 0, len(tp) - 1)
    lo, mid, hi = t["q10"][i, j], t["q50"][i, j], t["q90"][i, j]
    return np.minimum(lo, mid), mid, np.maximum(hi, mid)


def get_meta() -> dict[str, Any]:
    t = _load()
    meta, sample = t["meta"], t["sample"]
    n = len(sample["cycle"])
    idx = np.linspace(0, n - 1, min(SAMPLE_POINTS, n)).astype(int)
    default_flights = int(meta["mean_life"] * 0.6)
    central = ds.read_json("central.json")
    return ds.clean({
        "meta": {k: meta[k] for k in ("features", "temp_sensor", "rul_cap", "cycle_max", "temp_min", "temp_max", "mean_life")},
        "metrics": meta.get("metrics", []),
        "interval": {"coverage": meta.get("interval_coverage"), "width": meta.get("interval_width")},
        "sample": {k: np.round(v[idx], 2) for k, v in sample.items()},
        "gru_rmse": central.get("test_rmse") if central else None,
        "defaults": {
            "flights": default_flights,
            "hours": float(default_flights * 2),
            "temperature_c": float(np.round(np.median(sample["temp_c"]))),
        },
    })


def _curve(xs: np.ndarray, lo: np.ndarray, mid: np.ndarray, hi: np.ndarray) -> dict[str, list]:
    return {"x": np.round(xs, 2).tolist(), "low": np.round(lo, 1).tolist(),
            "mid": np.round(mid, 1).tolist(), "high": np.round(hi, 1).tolist()}


def predict(flights: int, hours: float, temperature: float, unit: str,
            critical: int, warning: int) -> dict[str, Any]:
    t = _load()
    meta, cap = t["meta"], float(t["meta"]["rul_cap"])
    critical, warning = fs.normalize_thresholds(critical, warning)
    temp_c = float(temperature) if unit == "C" else (float(temperature) - 32.0) / 1.8

    lo, mid, hi = (float(v[0]) for v in estimate(np.array([flights]), np.array([temp_c])))
    hpf = hours / flights
    status = "critical" if mid <= critical else ("warning" if mid <= warning else "ok")

    issues = []
    if flights > meta["cycle_max"]:
        issues.append({"code": "flights_above_range", "max": int(meta["cycle_max"])})
    if not meta["temp_min"] <= temp_c <= meta["temp_max"]:
        issues.append({"code": "temperature_out_of_range", "min": round(meta["temp_min"], 1),
                       "max": round(meta["temp_max"], 1)})

    temps = np.linspace(meta["temp_min"], meta["temp_max"], 60)
    flights_axis = np.linspace(1, meta["cycle_max"], 80)
    return ds.clean({
        "inputs": {"flights": flights, "hours": hours, "temperature": temperature, "unit": unit,
                   "temperature_c": round(temp_c, 2)},
        "estimate": {
            "remaining_flights": {"low": lo, "mid": mid, "high": hi},
            "remaining_hours": {"low": lo * hpf, "mid": mid * hpf, "high": hi * hpf},
            "hours_per_flight": hpf,
            "capped": mid >= cap - 0.5,
            "rul_cap": cap,
        },
        "status": status,
        "thresholds": {"critical": critical, "warning": warning},
        "plan_before": None if status == "ok" else {"flights": lo, "hours": lo * hpf},
        "issues": issues,
        "curves": {
            "temperature": _curve(temps, *estimate(np.full(60, flights), temps)),
            "flights": _curve(flights_axis, *estimate(flights_axis, np.full(80, temp_c))),
        },
    })

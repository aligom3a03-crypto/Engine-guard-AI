"""Low-level data access: test snapshot, precomputed predictions, result files.

Everything here reads files produced by the training scripts in `ml/`. Nothing is simulated.
"""
from __future__ import annotations

import csv
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from backend import config


class DataNotAvailable(Exception):
    """Raised when a required data file is missing. Mapped to HTTP 503 by the API layer."""


def clean(value: Any) -> Any:
    """Make a value JSON-safe: NaN/inf become None, numpy scalars become Python numbers."""
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return value


# ------------------------------------------------------------------ test snapshot
def test_file() -> Path | None:
    for path in config.TEST_FILES:
        if path.exists():
            return path
    return None


@lru_cache(maxsize=1)
def load_test() -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Returns (X_test [engines, steps, sensors], y_test [engines], feature names)."""
    path = test_file()
    if path is None:
        raise DataNotAvailable("Test data not found (data/FD001_test_only.npz).")
    d = np.load(path, allow_pickle=True)
    return d["X_test"].astype(float), d["y_test"].astype(float), [str(f) for f in d["features"]]


# ------------------------------------------------------------------ precomputed predictions
def available_models() -> list[str]:
    if not config.PREDICTIONS_FILE.exists():
        return []
    with np.load(config.PREDICTIONS_FILE) as d:
        return [k for k in config.MODEL_KEYS if k in d.files]


@lru_cache(maxsize=4)
def load_predictions(model: str) -> np.ndarray:
    if not config.PREDICTIONS_FILE.exists():
        raise DataNotAvailable("Predictions file not found (data/predictions.npz).")
    with np.load(config.PREDICTIONS_FILE) as d:
        if model not in d.files:
            raise DataNotAvailable(f"No predictions stored for model '{model}'.")
        return d[model].astype(float)


# ------------------------------------------------------------------ results
def _path(name: str) -> Path:
    return config.RESULTS_DIR / name


def result_exists(name: str) -> bool:
    return _path(name).exists()


@lru_cache(maxsize=16)
def read_json(name: str) -> Any | None:
    path = _path(name)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _num(text: str | None) -> Any:
    if text is None:
        return None
    t = text.strip()
    if t == "":
        return None
    try:
        return float(t)                      # handles 'inf', '-inf', 'nan' too
    except ValueError:
        return t


@lru_cache(maxsize=16)
def read_csv(name: str) -> list[dict[str, Any]] | None:
    path = _path(name)
    if not path.exists():
        return None
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [{k: _num(v) for k, v in row.items()} for row in csv.DictReader(f)]

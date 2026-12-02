"""Central configuration for the EngineGuard AI backend.

All paths are resolved relative to the repository root, so the same code runs locally
(uvicorn) and on Vercel (where the working directory is the project root).
Override with environment variables when needed.
"""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(os.getenv("ENGINEGUARD_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

# Test snapshot used by the fleet monitor. The slim file is preferred (it is what gets deployed).
TEST_FILES = [DATA_DIR / "FD001_test_only.npz", DATA_DIR / "FD001_windows_w30.npz"]
PREDICTIONS_FILE = DATA_DIR / "predictions.npz"          # precomputed model outputs (central, fedavg)
QUICK_GRID_FILE = MODELS_DIR / "quick_grid.npz"          # lookup table of the quick estimator

# Result files read by the API (all optional: missing files give clear "not available" responses).
RESULT_FILES = [
    "central.json", "local.json", "fedavg.json", "fedprox_experiments.json",
    "attacks_table.csv", "dp_table.csv", "compression_table.csv", "clients_scaling.csv",
]

RUL_CAP = 125.0
MODEL_KEYS = ("central", "fedavg")
APP_VERSION = "1.0.0"

# CORS: only needed when the frontend is served from a different origin (e.g. Vite dev server).
CORS_ORIGINS = [
    o.strip()
    for o in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
    if o.strip()
]

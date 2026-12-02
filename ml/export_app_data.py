# -*- coding: utf-8 -*-
"""
Exports the small files the web app needs, from the artifacts produced by the training scripts.

    python ml/export_app_data.py          (run from the repository root, venv active, PyTorch installed)

Reads  : data/FD001_windows_w30.npz        (phase1_cmapss_preprocessing.py)
         models/central_gru.pt, models/fedavg_gru.pt   (train_central.py, train_fedavg.py)
         models/quick_model.joblib          (train_quick_model.py)
Writes : data/FD001_test_only.npz   100 test engines (last 30 cycles x 15 sensors) + true RUL
         data/predictions.npz       stored predictions of the trained GRU models on those engines
         models/quick_grid.npz      lookup table of the quick estimator (so the API needs no scikit-learn)

The FastAPI backend reads only these files (plus results/*), so it needs just FastAPI + NumPy.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA, MODELS = ROOT / "data", ROOT / "models"
NPZ = DATA / "FD001_windows_w30.npz"
GRU_MODELS = {"central": MODELS / "central_gru.pt", "fedavg": MODELS / "fedavg_gru.pt"}
QUICK_MODEL = MODELS / "quick_model.joblib"

if not NPZ.exists():
    sys.exit(f"Missing {NPZ}. Copy it from your training folder or run ml/phase1_cmapss_preprocessing.py first.")

# 1) slim test snapshot ------------------------------------------------------------------------------------------
d = np.load(NPZ, allow_pickle=True)
X_test, y_test, features = d["X_test"].astype("float32"), d["y_test"].astype("float32"), d["features"]
np.savez_compressed(DATA / "FD001_test_only.npz", X_test=X_test, y_test=y_test, features=features)
print(f"[1] data/FD001_test_only.npz: {X_test.shape[0]} engines")

# 2) stored predictions of the real trained models ----------------------------------------------------------------
preds = {}
if any(p.exists() for p in GRU_MODELS.values()):
    import torch
    from fl_common import DEVICE, GRUModel, predict
    for key, path in GRU_MODELS.items():
        if not path.exists():
            print(f"[2] {key}: skipped (no {path.relative_to(ROOT)})")
            continue
        model = GRUModel(X_test.shape[2])
        model.load_state_dict(torch.load(path, map_location="cpu"))
        model.to(DEVICE)
        preds[key] = predict(model, X_test).astype("float32")
        rmse = float(np.sqrt(np.mean((preds[key] - y_test) ** 2)))
        print(f"[2] {key}: test RMSE = {rmse:.2f}   <- must match your training log")
if preds:
    np.savez_compressed(DATA / "predictions.npz", **preds)
else:
    print("[2] WARNING: no trained models found, so the fleet pages will report missing data")

# 3) quick-estimator lookup table ---------------------------------------------------------------------------------
if QUICK_MODEL.exists():
    import joblib
    import pandas as pd

    bundle = joblib.load(QUICK_MODEL)
    models, meta, sample = bundle["models"], bundle["meta"], bundle["sample"]
    cap = float(meta["rul_cap"])
    STEP = 0.1
    flights = np.arange(1, int(meta["cycle_max"]) + 51, dtype=float)
    temps = np.arange(meta["temp_min"] - 15, meta["temp_max"] + 15, STEP)
    gf, gt = np.meshgrid(flights, temps, indexing="ij")
    X = pd.DataFrame({"cycle": gf.ravel(), "temp_c": gt.ravel()})[meta["features"]]
    q = {k: np.clip(models[k].predict(X), 0, cap).reshape(gf.shape).astype("float32") for k in ("q10", "q50", "q90")}
    np.savez_compressed(MODELS / "quick_grid.npz", flights=flights, temps=temps, **q,
                        meta_json=np.array(json.dumps(meta)), s_cycle=np.asarray(sample["cycle"]),
                        s_temp_c=np.asarray(sample["temp_c"], dtype="float32"), s_rul=np.asarray(sample["rul"], dtype="float32"))
    rng = np.random.default_rng(0)
    fr = rng.integers(1, int(meta["cycle_max"]) + 1, 3000).astype(float)
    tr = rng.uniform(meta["temp_min"], meta["temp_max"], 3000)
    i = np.clip(np.round(fr - flights[0]).astype(int), 0, len(flights) - 1)
    j = np.clip(np.round((tr - temps[0]) / STEP).astype(int), 0, len(temps) - 1)
    exact = np.clip(models["q50"].predict(pd.DataFrame({"cycle": fr, "temp_c": tr})[meta["features"]]), 0, cap)
    diff = np.abs(q["q50"][i, j] - exact)
    print(f"[3] models/quick_grid.npz {gf.shape}: mean |grid - model| = {diff.mean():.2f} flights, 99% under {np.percentile(diff, 99):.1f}")
else:
    print(f"[3] skipped (no {QUICK_MODEL.relative_to(ROOT)}): the Quick Estimator page will report missing data")

print("\nDone. Commit data/FD001_test_only.npz, data/predictions.npz and models/quick_grid.npz (all small).")

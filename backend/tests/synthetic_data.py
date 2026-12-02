"""Builds a tiny SYNTHETIC project (same file formats as the real one) for automated tests only.

These numbers are made up and are never shipped to the app: the application always reads the real
files in data/, models/ and results/. Tests (and frontend fixtures) use this generator instead.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


def _write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def build(root: Path) -> Path:
    data, models, results = root / "data", root / "models", root / "results"
    for d in (data, models, results):
        d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)

    # --- fleet: 100 engines, last 30 cycles of 15 sensors
    features = np.array([f"s{i}" for i in (2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)])
    X = rng.normal(0.4, 0.15, (100, 30, 15)).astype("float32")
    y = np.clip(rng.gamma(2, 30, 100), 3, 125).astype("float32")
    np.savez(data / "FD001_test_only.npz", X_test=X, y_test=y, features=features)
    np.savez(data / "predictions.npz",
             central=np.clip(y + rng.normal(0, 13, 100), 0, 125).astype("float32"),
             fedavg=np.clip(y + rng.normal(0, 13, 100), 0, 125).astype("float32"))

    # --- quick estimator grid (monotonic in flights and temperature)
    flights = np.arange(1, 364, dtype=float)
    temps = np.arange(480, 545, 0.1)
    F, T = np.meshgrid(flights, temps, indexing="ij")
    base = np.clip(150 - 0.35 * F - 2.2 * (T - 490), 0, 125)
    meta = {"features": ["cycle", "temp_c"], "temp_sensor": "s4", "rul_cap": 125, "cycle_max": 313,
            "temp_min": 496.0, "temp_max": 528.0, "mean_life": 206.0,
            "metrics": [{"model": "Mean baseline", "cv_rmse": 41.7, "test_rmse": 41.9, "test_score": 33000.0},
                        {"model": "Flights only", "cv_rmse": 27.3, "test_rmse": 33.0, "test_score": 5300.0},
                        {"model": "Flights + temperature", "cv_rmse": 20.5, "test_rmse": 23.2, "test_score": 1100.0}],
            "interval_coverage": 0.83, "interval_width": 57.0}
    sample_n = 300
    np.savez(models / "quick_grid.npz", flights=flights, temps=temps,
             q10=np.clip(base - 25, 0, 125).astype("float32"), q50=base.astype("float32"),
             q90=np.clip(base + 25, 0, 125).astype("float32"), meta_json=np.array(json.dumps(meta)),
             s_cycle=rng.integers(1, 300, sample_n), s_temp_c=rng.uniform(496, 528, sample_n).astype("float32"),
             s_rul=rng.uniform(0, 125, sample_n).astype("float32"))

    # --- results
    json.dump({"test_rmse": 13.28, "test_score": 302.0}, open(results / "central.json", "w"))
    clients = [{"client": i, "engines": e, "windows": 100 * e, "val_rmse": 10.0, "test_rmse": r, "test_score": 500.0}
               for i, (e, r) in enumerate([(20, 16.2), (33, 14.5), (31, 14.0), (6, 20.3), (10, 25.0)])]
    json.dump({"n_clients": 5, "alpha": 0.5, "mean_test_rmse": 18.0, "mean_test_score": 850.0, "clients": clients},
              open(results / "local.json", "w"))
    json.dump({"test_rmse": 13.16, "test_score": 274.0, "rounds": 30,
               "history": {"round": list(range(1, 31)), "test_rmse": list(np.linspace(24, 13.2, 30)),
                           "val_rmse": [1.0] * 30, "test_score": [1.0] * 30}}, open(results / "fedavg.json", "w"))
    prox = {}
    for a in (0.1, 0.5, 5.0):
        for mu, v in ((0.0, 13.4), (0.01, 14.1), (0.1, 19.8)):
            prox[f"a{a}_mu{mu}_s42"] = {"alpha": a, "mu": mu, "seed": 42, "last5_rmse": v}
    json.dump(prox, open(results / "fedprox_experiments.json", "w"))

    rows = []
    for d, b in (("fedavg", 14.28), ("median", 15.28), ("trimmed_mean", 15.27), ("krum", 20.52)):
        rows.append(["none", 0, d, b, "", 340])
    for atk in ("label_poison", "sign_flip"):
        for pct in (10, 20, 30):
            for d in ("fedavg", "median", "trimmed_mean", "krum"):
                rows.append([atk, pct, d, 14 + pct * 1.2 if d == "fedavg" else 15 + pct * 0.05, "", 400 + pct * 20])
    _write_csv(results / "attacks_table.csv", ["attack", "malicious_pct", "defense", "rmse", "rmse_std", "score"], rows)
    _write_csv(results / "dp_table.csv", ["setting", "noise_multiplier", "epsilon", "test_rmse", "test_score"], [
        ["No DP (FedAvg)", "", "", 19.24, 1040.5], ["Clip only (no noise)", 0.0, "inf", 19.79, 1492.9],
        ["DP noise=0.5", 0.5, 80.47, 20.15, 970.3], ["DP noise=1.0", 1.0, 19.91, 20.48, 901.6],
        ["DP noise=2.0", 2.0, 6.83, 21.46, 910.3], ["DP noise=4.0", 4.0, 2.86, 33.9, 7008.6]])
    _write_csv(results / "compression_table.csv", ["method", "upload_mb", "rmse", "score", "compression_x"], [
        ["Full (float32)", 34.1, 14.28, 341, 1.0], ["Quantization 8-bit", 8.66, 14.26, 339, 3.94],
        ["Quantization 4-bit", 4.4, 14.28, 337, 7.76], ["Top-k 10% + EF", 6.82, 18.06, 992, 5.0],
        ["Top-k 1% + EF", 0.68, 20.74, 848, 50.03]])
    _write_csv(results / "clients_scaling.csv", ["n_clients", "rmse_mean", "rmse_std", "score_mean", "engines_total"], [
        [1, 18.51, 1.45, 1039, 10], [2, 18.10, 1.49, 1209, 20], [3, 16.64, 1.24, 814, 30],
        [5, 15.96, 1.04, 559, 50], [7, 15.87, 1.53, 600, 70], [10, 15.71, 1.06, 531, 100]])
    return root

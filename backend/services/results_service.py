"""Experiment results written by the scripts in `ml/` (federated learning, security, privacy)."""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from backend.services import data_service as ds

DEFENSE_ORDER = ["fedavg", "median", "trimmed_mean", "krum", "multikrum"]


def federated() -> dict[str, Any]:
    central, local, fed = ds.read_json("central.json"), ds.read_json("local.json"), ds.read_json("fedavg.json")
    prox_raw = ds.read_json("fedprox_experiments.json")

    fedprox = None
    if prox_raw:
        groups: dict[tuple[float, float], list[float]] = defaultdict(list)
        for run in prox_raw.values():
            groups[(float(run["alpha"]), float(run["mu"]))].append(float(run["last5_rmse"]))
        fedprox = [
            {"alpha": a, "mu": mu, "method": "fedavg" if mu == 0 else "fedprox",
             "label": "FedAvg" if mu == 0 else f"FedProx (μ={mu:g})", "rmse": sum(v) / len(v), "runs": len(v)}
            for (a, mu), v in sorted(groups.items())
        ]

    return ds.clean({
        "centralized": {"test_rmse": central["test_rmse"], "test_score": central["test_score"]} if central else None,
        "local": {
            "mean_test_rmse": local["mean_test_rmse"], "mean_test_score": local["mean_test_score"],
            "n_clients": local.get("n_clients"), "alpha": local.get("alpha"),
            "clients": local.get("clients", []),
        } if local else None,
        "fedavg": {
            "test_rmse": fed["test_rmse"], "test_score": fed["test_score"], "rounds": fed.get("rounds"),
            "history": {"round": fed["history"]["round"], "test_rmse": fed["history"]["test_rmse"]},
        } if fed and fed.get("history") else None,
        "fedprox": fedprox,
    })


def security() -> dict[str, Any]:
    rows = ds.read_csv("attacks_table.csv")
    if rows is None:
        return {"available": False, "rows": [], "attacks": [], "defenses": []}
    rows = [dict(r) for r in rows]
    for r in rows:
        r["malicious_pct"] = int(r["malicious_pct"]) if r.get("malicious_pct") is not None else 0
    attacks = [a for a in dict.fromkeys(r["attack"] for r in rows) if a != "none"]
    present = {r["defense"] for r in rows}
    return ds.clean({"available": True, "rows": rows, "attacks": attacks,
                     "defenses": [d for d in DEFENSE_ORDER if d in present]})


def privacy() -> dict[str, Any]:
    dp = ds.read_csv("dp_table.csv")
    if dp is not None:
        dp = [dict(r) for r in dp]
        for r in dp:
            eps, noise = r.get("epsilon"), r.get("noise_multiplier")
            r["epsilon_infinite"] = isinstance(eps, float) and math.isinf(eps)
            r["kind"] = "no_dp" if noise is None else ("clip_only" if noise == 0 else "dp")
    compression = ds.read_csv("compression_table.csv")
    scaling = ds.read_csv("clients_scaling.csv")
    return ds.clean({
        "dp": dp or [], "compression": compression or [], "scaling": scaling or [],
        "available": {"dp": dp is not None, "compression": compression is not None, "scaling": scaling is not None},
    })

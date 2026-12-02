"""Exports real API responses (computed from SYNTHETIC test data) as JSON fixtures for the frontend tests.

Run from the repository root:   python -m backend.tests.export_fixtures
The fixtures only exist so the React tests can render every page without a running server.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from backend import config
from backend.services import data_service, quick_service
from backend.tests.synthetic_data import build

OUT = Path(__file__).resolve().parents[2] / "frontend" / "src" / "test" / "fixtures"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = build(Path(tmp))
        config.DATA_DIR, config.MODELS_DIR, config.RESULTS_DIR = root / "data", root / "models", root / "results"
        config.TEST_FILES = [root / "data" / "FD001_test_only.npz"]
        config.PREDICTIONS_FILE = root / "data" / "predictions.npz"
        config.QUICK_GRID_FILE = root / "models" / "quick_grid.npz"
        for fn in (data_service.load_test, data_service.load_predictions, data_service.read_json,
                   data_service.read_csv, quick_service._load):
            fn.cache_clear()

        from backend.main import app
        client = TestClient(app)
        calls = {
            "health": client.get("/api/health"),
            "models": client.get("/api/models"),
            "fleet": client.get("/api/fleet"),
            "predict_meta": client.get("/api/predict/meta"),
            "predict": client.post("/api/predict", json={"flights": 124, "hours": 248, "temperature": 510, "unit": "C"}),
            "federated": client.get("/api/federated/results"),
            "security": client.get("/api/security/results"),
            "privacy": client.get("/api/privacy/results"),
        }
        fleet = calls["fleet"].json()
        worst = min(fleet["engines"], key=lambda e: e["predicted_rul"])["engine"]
        calls["engine"] = client.get(f"/api/engine/{worst}")
        for name, response in calls.items():
            assert response.status_code == 200, (name, response.status_code, response.text[:200])
            (OUT / f"{name}.json").write_text(json.dumps(response.json(), ensure_ascii=False), encoding="utf-8")
        print(f"wrote {len(calls)} fixtures to {OUT} (worst engine = {worst})")


if __name__ == "__main__":
    main()

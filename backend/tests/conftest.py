import pytest
from fastapi.testclient import TestClient

from backend import config
from backend.services import data_service, quick_service
from backend.tests.synthetic_data import build


def _clear_caches():
    data_service.load_test.cache_clear()
    data_service.load_predictions.cache_clear()
    data_service.read_json.cache_clear()
    data_service.read_csv.cache_clear()
    quick_service._load.cache_clear()


@pytest.fixture()
def project(tmp_path, monkeypatch):
    """A synthetic project directory wired into backend.config."""
    root = build(tmp_path)
    monkeypatch.setattr(config, "DATA_DIR", root / "data")
    monkeypatch.setattr(config, "MODELS_DIR", root / "models")
    monkeypatch.setattr(config, "RESULTS_DIR", root / "results")
    monkeypatch.setattr(config, "TEST_FILES", [root / "data" / "FD001_test_only.npz"])
    monkeypatch.setattr(config, "PREDICTIONS_FILE", root / "data" / "predictions.npz")
    monkeypatch.setattr(config, "QUICK_GRID_FILE", root / "models" / "quick_grid.npz")
    _clear_caches()
    yield root
    _clear_caches()


@pytest.fixture()
def client(project):
    from backend.main import app
    return TestClient(app)

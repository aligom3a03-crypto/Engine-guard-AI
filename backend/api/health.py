from fastapi import APIRouter

from backend import config
from backend.services import data_service as ds

router = APIRouter(tags=["health"])


@router.get("/health")
def health():
    """Liveness + which data files are present (useful right after a deployment)."""
    return {
        "status": "ok",
        "version": config.APP_VERSION,
        "models": ds.available_models(),
        "files": {
            "test_data": ds.test_file() is not None,
            "predictions": config.PREDICTIONS_FILE.exists(),
            "quick_grid": config.QUICK_GRID_FILE.exists(),
            "results": {name: ds.result_exists(name) for name in config.RESULT_FILES},
        },
    }

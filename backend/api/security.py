from fastapi import APIRouter

from backend.services import results_service

router = APIRouter(prefix="/security", tags=["security"])


@router.get("/results")
def security_results():
    """Attack x defense x % malicious clients (RMSE and Score)."""
    return results_service.security()

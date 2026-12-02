from fastapi import APIRouter

from backend.services import results_service

router = APIRouter(prefix="/privacy", tags=["privacy"])


@router.get("/results")
def privacy_results():
    """Differential privacy trade-off, communication compression and effect of the number of clients."""
    return results_service.privacy()

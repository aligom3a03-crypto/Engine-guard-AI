from fastapi import APIRouter

from backend.services import results_service

router = APIRouter(prefix="/federated", tags=["federated learning"])


@router.get("/results")
def federated_results():
    """Centralized vs local-only vs FedAvg, FedAvg convergence and FedAvg vs FedProx."""
    return results_service.federated()

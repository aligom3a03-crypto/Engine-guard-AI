from fastapi import APIRouter

from backend.api import federated, fleet, health, prediction, privacy, security

api_router = APIRouter(prefix="/api")
for module in (health, fleet, prediction, federated, security, privacy):
    api_router.include_router(module.router)

"""EngineGuard AI - FastAPI application.

Local:   uvicorn backend.main:app --reload --port 8000
Vercel:  exposed through api/index.py (see vercel.json)
"""
from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

from backend import config
from backend.api.routes import api_router
from backend.services.data_service import DataNotAvailable

app = FastAPI(
    title="EngineGuard AI API",
    version=config.APP_VERSION,
    description="Privacy-preserving predictive maintenance for aircraft engines (federated learning on NASA C-MAPSS).",
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
    redoc_url=None,
)

app.add_middleware(GZipMiddleware, minimum_size=1024)
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.middleware("http")
async def cache_headers(request: Request, call_next):
    """Results are baked into each deployment, so GET responses can be cached by the CDN briefly."""
    response = await call_next(request)
    if request.method == "GET" and response.status_code == 200 and request.url.path.startswith("/api/") \
            and not request.url.path.startswith(("/api/health", "/api/docs", "/api/openapi")):
        response.headers.setdefault("Cache-Control", "public, max-age=30, s-maxage=300, stale-while-revalidate=600")
    return response


@app.exception_handler(DataNotAvailable)
async def data_not_available(_: Request, err: DataNotAvailable):
    return JSONResponse(status_code=503, content={"detail": str(err), "code": "data_not_available"})


app.include_router(api_router)

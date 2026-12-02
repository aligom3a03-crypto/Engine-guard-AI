"""Vercel entrypoint. Vercel loads the top-level `app` variable from this file.

The real application lives in backend/main.py; this shim only puts the repository root on sys.path
so that `import backend...` works inside the serverless function.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.main import app  # noqa: E402,F401

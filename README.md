# EngineGuard AI

**Privacy-preserving predictive maintenance for aircraft engines using federated learning.**
Several (simulated) airlines train one shared remaining-useful-life (RUL) model on the NASA C-MAPSS turbofan data **without sharing raw sensor data**. This repository contains the complete graduation project: the machine-learning pipeline (`ml/`), a FastAPI backend, and a bilingual (English / Arabic) React dashboard, ready to deploy on Vercel.

## Contents
1. [Features](#features) · 2. [Architecture](#architecture) · 3. [Technology stack](#technology-stack) · 4. [Project structure](#project-structure)
5. [Local installation](#local-installation) · 6. [Environment variables](#environment-variables) · 7. [Deploying to Vercel](#deploying-to-vercel) · 8. [GitHub workflow](#github-workflow)
9. [AI / ML components](#ai--ml-components) · 10. [Federated learning](#federated-learning) · 11. [Security](#security) · 12. [Privacy](#privacy) · 13. [Dataset](#dataset)
14. [Testing](#testing) · 15. [Troubleshooting](#troubleshooting) · 16. [Limitations](#limitations-and-honest-notes) · 17. [Graduation project information](#graduation-project-information)

## Features

| Page | What it does |
|---|---|
| **Overview** | Project summary, fleet KPIs, how the system works, key results, top maintenance alerts |
| **Fleet Monitor** | Predicted RUL for every engine, severity levels, filters, search, CSV maintenance report |
| **Engine Details** | Gauge, recommended action, last 30 cycles of sensor data, comparison with the fleet average |
| **Quick Estimator** | Remaining flights/hours from flights flown and turbine temperature, with a 10%-90% range and what-if curves |
| **Federated Learning Lab** | Centralized vs local-only vs FedAvg, convergence, per-client gains, FedAvg vs FedProx |
| **Security** | Label poisoning and sign flipping versus Median, Trimmed Mean and Krum |
| **Privacy & Efficiency** | Differential privacy trade-off, communication compression, effect of the number of clients |
| **About** | Problem, method, limitations, references, team |

Also: English/Arabic interface with full right-to-left layout, adjustable alert thresholds, model switch (centralized / federated), responsive layout (phone to desktop), loading / error / empty states.

## Architecture

```text
                         Vercel project (one repository)
 ┌─────────────────────────────────────────────────────────────────────────┐
 │  Browser                                                                │
 │    │  /*  (static files + SPA fallback)      /api/*                     │
 │    ▼                                           ▼                        │
 │  React + Vite app  ──── fetch /api/... ───►  Python function            │
 │  (frontend/dist)                              api/index.py → FastAPI    │
 │                                               backend/main.py           │
 │                                                    │ reads (read-only)  │
 │                                                    ▼                    │
 │                                     data/  models/quick_grid.npz  results/
 └─────────────────────────────────────────────────────────────────────────┘
        Training happens offline (ml/ scripts, PyTorch) and produces those files.
```

* The API serves **stored outputs of the real trained models** (predictions, experiment results, the quick-estimator lookup table). Nothing is mocked or random.
* PyTorch and scikit-learn are **not** needed at runtime, so the Python function stays tiny (FastAPI + NumPy).
* In production the frontend calls `/api` on the same domain, so no CORS configuration is needed.

## Technology stack

| Layer | Tools |
|---|---|
| Frontend | React 19, Vite, React Router, Recharts, lucide-react (plain CSS design system, logical properties for RTL) |
| Backend | FastAPI, NumPy (standard-library `csv`/`json` for results) |
| ML (offline) | PyTorch (GRU), scikit-learn, Opacus (DP-SGD), Pandas, Matplotlib |
| Tests | pytest + FastAPI TestClient, Vitest + Testing Library |
| Deployment | Vercel (static frontend + Python function) |

## Project structure

```text
engineguard-ai/
├── frontend/                 React + Vite dashboard
│   ├── src/
│   │   ├── components/       Layout, Sidebar, Topbar, StatCard, StatusBadge, ChartCard, DataTable, Gauge, ...
│   │   ├── pages/            Overview, Fleet, EngineDetails, QuickEstimator, FederatedLearning, Security, Privacy, About
│   │   ├── services/api.js   the only place that calls the backend
│   │   ├── context/          settings (language, model, thresholds)
│   │   ├── i18n/             English + Arabic strings
│   │   ├── config/team.js    EDIT: names shown on the About page
│   │   └── test/             Vitest tests + fixtures
│   └── package.json
├── backend/                  FastAPI application
│   ├── main.py               app + middleware
│   ├── config.py             paths and environment variables
│   ├── api/                  routers: health, fleet, prediction, federated, security, privacy
│   ├── services/             data access, fleet logic, quick estimator, results
│   ├── tests/                pytest suite + synthetic test-data generator
│   └── requirements.txt
├── api/index.py              Vercel entrypoint (exposes `app`)
├── data/  models/  results/  files read by the API (see the README inside each folder)
├── ml/                       training / experiment scripts and export_app_data.py
├── scripts/                  import_deploy_data.py
├── legacy/streamlit/         the original Streamlit app (kept until the new one is verified)
├── docs/MIGRATION.md         what was migrated and how
├── requirements.txt          runtime dependencies used by Vercel
├── vercel.json
└── README.md
```

## Local installation

Requirements: **Python 3.10+** and **Node.js 20.19+** (22 recommended).

### 1. Put the data files in place
The API reads files that already exist from your previous work. Either copy them from the old Streamlit `deploy/` folder:
```powershell
python scripts/import_deploy_data.py "C:\Users\<you>\Documents\FG001\deploy"
```
or regenerate them from the trained models (needs PyTorch and the training artifacts, see [AI / ML components](#ai--ml-components)):
```powershell
python ml/export_app_data.py
```

### 2. Run the backend (FastAPI)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1            # macOS/Linux: source .venv/bin/activate
pip install -r backend/requirements.txt
uvicorn backend.main:app --reload --port 8000
```
Check it: <http://localhost:8000/api/health> and the interactive docs at <http://localhost:8000/api/docs>.

### 3. Run the frontend (React + Vite), in a second terminal
```powershell
cd frontend
npm install
npm run dev
```
Open <http://localhost:5173>. The dev server proxies `/api` to `http://127.0.0.1:8000`.

### Production build
```powershell
cd frontend
npm run build       # output in frontend/dist
npm run preview     # serves the build on http://localhost:4173 (also proxies /api)
```

### API endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | status and which data files are present |
| GET | `/api/models` | available prediction models |
| GET | `/api/fleet?model=&critical=&warning=` | per-engine predictions, severity, summary metrics |
| GET | `/api/engine/{id}` | one engine: last 30 cycles of sensors and the fleet average |
| GET | `/api/predict/meta` | quick-estimator ranges, defaults, accuracy table, training sample |
| POST | `/api/predict` | quick estimate from `{flights, hours, temperature, unit}` |
| GET | `/api/federated/results` | centralized / local / FedAvg / FedProx results |
| GET | `/api/security/results` | attack x defense x % malicious clients |
| GET | `/api/privacy/results` | differential privacy, compression, number of clients |

If a data file is missing the API answers `503` with a clear message (never a crash), and the UI shows it.

## Environment variables

**No secrets are used anywhere in this project.** All variables are optional:

| Variable | Where | Default | Purpose |
|---|---|---|---|
| `VITE_API_URL` | frontend (build time) | empty = same origin `/api` | only if the API is hosted on another domain |
| `VITE_DEV_API_TARGET` | frontend dev server | `http://127.0.0.1:8000` | where the dev proxy forwards `/api` |
| `CORS_ORIGINS` | backend | `http://localhost:5173,http://127.0.0.1:5173` | comma-separated origins allowed when the frontend is on another domain |
| `ENGINEGUARD_ROOT` | backend | repository root | folder that contains `data/`, `models/`, `results/` |

See `frontend/.env.example`. Never commit a real `.env` (it is git-ignored).

## Deploying to Vercel

The repository is configured as **one Vercel project**: the Vite build is served statically and `/api/*` is rewritten to the Python function in `api/index.py` (see `vercel.json`).

1. Push the repository to GitHub (see below).
2. On Vercel: **Add New... > Project > Import** the repository.
3. **Framework Preset: Other.** Leave *Root Directory* as the repository root. Build, install and output settings come from `vercel.json` (`npm --prefix frontend ci`, `npm --prefix frontend run build`, output `frontend/dist`).
4. **Environment variables: none required.**
5. Click **Deploy**.
6. Verify: open `https://<your-project>.vercel.app/api/health` (JSON with `"status": "ok"` and the list of files), then the site itself.

Notes
* The Node.js version in *Project Settings > General* must be **20.19 or newer** (22.x recommended).
* Every push to `main` redeploys automatically; pull requests get preview URLs.
* Heavy files are excluded from the Python function (`excludeFiles` in `vercel.json`): the frontend sources, `ml/`, `legacy/`, model weights and tests.

**What cannot run on Vercel, and what replaces it.** Streamlit needs a long-running Python server with WebSockets, which Vercel's serverless model does not provide; it is replaced by React + FastAPI. PyTorch inference does not fit comfortably in a serverless function, so predictions of the trained models are computed offline and stored in `data/predictions.npz` (the quick estimator is exported as a lookup table). Training and the federated-learning experiments always run offline. If you later need live inference, keep `backend/services/` as the integration point and move the inference to an external server.

## GitHub workflow

```bash
git init
git add .
git commit -m "Migrate EngineGuard AI to React and FastAPI"
git branch -M main
git remote add origin https://github.com/<your-user>/engineguard-ai.git
git push -u origin main
```
Later changes: `git add .`, `git commit -m "..."`, `git push origin main`. Vercel redeploys on every push.
Before pushing, edit `frontend/src/config/team.js` (the repository and the About page are public).

## AI / ML components

All training code is in `ml/` (run it from the repository root, e.g. `python ml/train_central.py`; raw C-MAPSS files go in `data/`):

| Script | Purpose |
|---|---|
| `phase1_cmapss_preprocessing.py` | load FD001, drop constant sensors, normalise, 30-cycle sliding windows, RUL capped at 125 |
| `train_central.py` | centralized GRU baseline (upper bound) |
| `train_local.py` | non-IID client split + local-only training (lower bound) |
| `train_fedavg.py` | FedAvg implemented in PyTorch |
| `train_fedprox.py` | FedAvg vs FedProx across heterogeneity levels |
| `train_attacks.py` | label poisoning / sign flipping vs Median, Trimmed Mean, Krum |
| `train_dp.py` | DP-SGD (Opacus) with an RDP privacy accountant |
| `train_extras.py` | communication compression, effect of the number of clients |
| `train_quick_model.py` | quick estimator: monotonic gradient boosting on flights + turbine temperature |
| `export_app_data.py` | exports the small files the web app reads |

Model: 2-layer GRU (64 hidden units) predicting RUL from a window of 30 cycles x 15 sensors; metrics are RMSE and the C-MAPSS asymmetric Score (late predictions are penalised more).

| Test RMSE (FD001, cycles) | Value |
|---|---|
| Centralized | 13.28 |
| Federated (FedAvg) | 13.16 |
| Local only (mean of 5 clients) | 17.99 |
| Quick estimator (flights + temperature) | 23.18 |

Single seed; differences below roughly 1 RMSE should not be over-interpreted.

## Federated learning
Clients keep their data and send only model updates. FedAvg averages the updates weighted by data size. Heterogeneity is simulated with a Dirichlet split over engine lifetime. Results: FedAvg matches the centralized model and clearly beats local-only training, with the largest gains for clients holding few engines. FedProx added no benefit in this (mildly heterogeneous) setting.

## Security
Simulated attacks: **label poisoning** (reversed RUL labels) and **sign flipping** (reversed, amplified updates) with 10-30% malicious clients. Without a defense FedAvg degrades sharply (RMSE 33.6 and 47.4 at 30% malicious); **Median** and **Trimmed Mean** stay between roughly 15 and 18. Krum is robust but loses accuracy even without attackers.

## Privacy
DP-SGD with per-sample clipping and Gaussian noise; the privacy budget epsilon is tracked with an RDP accountant. At noise multiplier 2.0 (epsilon about 6.8) RMSE rises from 19.2 to 21.5 in the same training budget. Epsilon is per training window, not per engine. Communication compression: 4-bit quantization shrinks updates 7.8x with no accuracy loss; top-k sparsification loses accuracy.

## Dataset
NASA C-MAPSS turbofan engine degradation simulation, subset FD001 (public). Citation:
A. Saxena and K. Goebel (2008), "Turbofan Engine Degradation Simulation Data Set", NASA Ames Prognostics Data Repository, Moffett Field, CA.
The data has no operating hours; the quick estimator therefore uses flights (cycles) and the low-pressure-turbine outlet temperature (T50), and uses hours only to convert remaining flights into remaining hours.

## Testing
```powershell
pip install -r backend/requirements-dev.txt
pytest backend/tests          # API tests on synthetic data (same file formats as the real data)
cd frontend
npm test                      # renders every page in English and Arabic against API fixtures
```
The synthetic data (`backend/tests/synthetic_data.py`) and the frontend fixtures exist only for tests; the application always reads the real files.

## Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| Vercel `404 NOT_FOUND` on the site | Output directory not built. Check the build log; `outputDirectory` must be `frontend/dist` and the build must succeed |
| `/api/...` returns 404 or HTML | Framework Preset must be **Other** (not FastAPI or Vite), and `vercel.json` must be at the repository root |
| Deep link such as `/fleet` shows 404 after refresh | The SPA rewrite in `vercel.json` is missing or edited |
| API answers `503 data_not_available` | `data/`, `models/quick_grid.npz` or `results/` files are missing in the repository. Run `python scripts/import_deploy_data.py ...` and commit them |
| `ModuleNotFoundError: backend` in function logs | `api/index.py` was moved or edited; it must add the repository root to `sys.path` |
| `ModuleNotFoundError: fastapi/numpy` | the root `requirements.txt` was changed; Vercel installs from it |
| Build error from `npm ci` | `package-lock.json` out of sync: run `npm install` in `frontend/` and commit the lock file |
| Build error about Node version | set Node.js 22.x in Project Settings > General |
| Function larger than the size limit | make sure `frontend/node_modules` is not committed and the `excludeFiles` list in `vercel.json` is intact |
| Browser CORS error | only when the API is on another domain: set `CORS_ORIGINS` on the backend and `VITE_API_URL` on the frontend |
| `Cannot reach the API` in local development | start `uvicorn backend.main:app --port 8000` first |

## Limitations and honest notes
* C-MAPSS is simulated data; real fleets may behave differently.
* Federated learning is simulated on one machine; clients are trained one after another.
* Most experiments use a single seed.
* Privacy budgets are per training window, not per engine.
* The quick estimator is calibrated on the simulated engine and is a screening tool, not an airworthiness decision.
* The Vercel configuration follows the platform's Python-runtime conventions but must be confirmed with a first deployment of your own repository.

## Graduation project information
Fill in `frontend/src/config/team.js`: university, department, supervisor, team members and year. They are displayed on the **About** page in both languages.

# Migration report: Streamlit to React + FastAPI + Vercel

This document records what the original application did, how each part was migrated, and the decisions behind it.

## 1. What the Streamlit application did (inspected from `legacy/streamlit/app.py`)

* 8 pages: Overview, Fleet Monitor, Engine Details, Quick Estimator, Federated Learning Lab, Security, Privacy & Efficiency, About.
* Sidebar: language (English/Arabic with RTL), prediction model (centralized / FedAvg), alert thresholds (critical, warning).
* Data and models it used:
  * `data/FD001_windows_w30.npz` or the slim `data/FD001_test_only.npz`: 100 test engines (30 cycles x 15 sensors) and true RUL.
  * `models/central_gru.pt`, `models/fedavg_gru.pt`: PyTorch GRU weights, run through `fl_common.py` (needs PyTorch). On the hosted version these were replaced by `data/predictions.npz`.
  * `models/quick_model.joblib` (scikit-learn) or `models/quick_grid.npz` (lookup table) for the quick estimator.
  * `results/*.json|csv`: outputs of the experiment scripts.
* No API keys, passwords or secrets anywhere.
* Not suitable for Vercel: Streamlit itself (long-running server + WebSockets) and PyTorch inference.

## 2. Mapping

| Streamlit feature | React page / component | API endpoint | Backend module |
|---|---|---|---|
| Overview (KPIs, how it works, key results, alerts) | `pages/Overview.jsx` | `/api/fleet`, `/api/federated/results` | `fleet_service`, `results_service` |
| Fleet Monitor (donut, sorted bars, scatter, table, CSV) | `pages/Fleet.jsx` | `/api/fleet` | `fleet_service` |
| Engine Details (gauge, sensors, fleet average) | `pages/EngineDetails.jsx`, `components/Gauge.jsx` | `/api/engine/{id}` | `fleet_service` |
| Quick Estimator (inputs, what-if, map, accuracy table) | `pages/QuickEstimator.jsx` | `/api/predict`, `/api/predict/meta` | `quick_service` |
| Federated Learning Lab | `pages/FederatedLearning.jsx` | `/api/federated/results` | `results_service.federated` |
| Security | `pages/Security.jsx` | `/api/security/results` | `results_service.security` |
| Privacy & Efficiency | `pages/Privacy.jsx` | `/api/privacy/results` | `results_service.privacy` |
| About | `pages/About.jsx`, `config/team.js` | none | none |
| Sidebar (language, model, thresholds) | `Topbar.jsx`, `context/SettingsContext.jsx` | query parameters | `api/fleet.py` |
| `TR` translation dictionary | `i18n/translations.generated.js` (generated from it) + `translations.extra.js` | none | none |

The business logic is unchanged: severity classification, RMSE and the C-MAPSS Score, threshold handling (warning is always above critical), the quick estimator's nearest-grid lookup, conversion of remaining flights to hours using the engine's hours per flight, range warnings, and the handling of infinite epsilon.

## 3. Decisions

1. **Predictions come from stored model outputs, not live PyTorch.** The same approach the hosted Streamlit version already used. It keeps the serverless function tiny and the numbers identical to training (`ml/export_app_data.py` prints the test RMSE so you can compare with your training logs).
2. **The quick estimator uses the exported lookup table**, so scikit-learn is not needed at runtime. Measured difference from the real model: mean 0.04 flights, 99% of random points under 1.6 flights.
3. **Vercel entrypoint is `api/index.py`**, a thin shim that imports `backend.main:app`. This keeps the requested `backend/` structure while following Vercel's file-based Python function convention. `vercel.json` rewrites `/api/*` to it and everything else to the SPA.
4. **Plain CSS instead of a UI framework** to keep the build simple and RTL correct (logical properties).
5. **Route-level code splitting** keeps the first load small (the charting library loads only on chart pages).
6. **No fake data in the app.** Synthetic data exists only in `backend/tests` and `frontend/src/test/fixtures` for automated tests.

## 4. Files

### Created
Everything under `frontend/`, `backend/`, `api/`, `docs/`, `scripts/`, `ml/export_app_data.py`, `vercel.json`, `requirements.txt`, `.gitignore`, `README.md`, and the small READMEs in `data/`, `models/`, `results/`, `legacy/streamlit/`.

### Moved (unchanged)
* `app.py`, `dashboard.py`, `prepare_deploy.py`, `config.toml` to `legacy/streamlit/`.
* `phase1_cmapss_preprocessing.py`, `train_*.py`, `fl_common.py` to `ml/` (they use paths relative to the repository root, so run them from the root, e.g. `python ml/train_central.py`).

### Removed
Nothing. Streamlit files are kept in `legacy/` until the React version is verified in production.

## 5. Verification performed

* Backend: 16 pytest tests (fleet logic, threshold rules, model switching, quick-estimator monotonicity and unit conversion, out-of-range warnings, strict JSON for infinite values, missing-file behaviour).
* Frontend: 33 Vitest tests (every page in English and Arabic against API responses, language and direction switching, threshold re-querying, filters, CSV export, debounced estimator calls, error and empty states, translation completeness).
* Real browser (Chromium): all pages in both languages on desktop and phone sizes, with no console errors, no horizontal overflow and charts rendered.
* Not verifiable without your accounts: the actual Vercel deployment.

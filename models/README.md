# models/

| File | Used by | Note |
|---|---|---|
| `quick_grid.npz` | API (Quick Estimator) | lookup table exported from `quick_model.joblib` by `ml/export_app_data.py` |
| `central_gru.pt`, `fedavg_gru.pt` | `ml/export_app_data.py` | trained PyTorch GRU weights (about 170 KB each). **Not** loaded by the API |
| `quick_model.joblib` | `ml/export_app_data.py` | scikit-learn quantile models. **Not** loaded by the API |

The weights and the joblib file are kept in the repository (they are the real models) but are excluded from the Vercel function bundle.

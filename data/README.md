# data/

Files used by the API (created by `python ml/export_app_data.py`, or copied with `python scripts/import_deploy_data.py <old deploy folder>`):

| File | Content |
|---|---|
| `FD001_test_only.npz` | 100 test engines (last 30 cycles x 15 sensors) and their true RUL |
| `predictions.npz` | stored predictions of the trained GRU models (`central`, `fedavg`) on those engines |

Training-only files (raw C-MAPSS `*.txt`, `FD001_windows_w30.npz`) are git-ignored; recreate them with `ml/phase1_cmapss_preprocessing.py`.

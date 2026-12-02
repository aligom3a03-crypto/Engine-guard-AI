# -*- coding: utf-8 -*-
"""
بيجهّز مجلد deploy/ نضيف وخفيف جاهز يترفع على GitHub ويتنشر على Streamlit Community Cloud.

بيعمل إيه:
  1) ملف اختبار خفيف (100 محرك بس) بدل ملف التدريب الكبير
  2) تنبؤات النماذج (المركزي والاتحادي) محسوبة مسبقاً، فالاستضافة مش محتاجة PyTorch
  3) جدول جاهز للمقدّر السريع، فالاستضافة مش محتاجة scikit-learn
  4) نسخ نتايج التجارب (JSON وCSV) والتطبيق وملف الإعدادات
  5) requirements.txt و README.md و .gitignore

التشغيل (من مجلد FG001 والـ venv متفعّل):   python prepare_deploy.py
"""
import json
import os
import shutil
import sys

import numpy as np

OUT = "deploy"
NPZ_FILE = "data/FD001_windows_w30.npz"
MODELS = {"central": "models/central_gru.pt", "fedavg": "models/fedavg_gru.pt"}
QUICK_MODEL = "models/quick_model.joblib"
RESULT_FILES = ["central.json", "local.json", "fedavg.json", "fedprox_experiments.json",
                "attacks_table.csv", "dp_table.csv", "compression_table.csv", "clients_scaling.csv"]

if os.path.exists(OUT):
    shutil.rmtree(OUT)
for sub in ("data", "models", "results", ".streamlit"):
    os.makedirs(f"{OUT}/{sub}")

for need in (NPZ_FILE, "app.py"):
    if not os.path.exists(need):
        sys.exit(f"مش لاقي {need}. شغّل السكريبت من مجلد FG001.")

# %% 1) ملف الاختبار الخفيف
d = np.load(NPZ_FILE, allow_pickle=True)
X_test, y_test, feats = d["X_test"].astype("float32"), d["y_test"].astype("float32"), d["features"]
np.savez_compressed(f"{OUT}/data/FD001_test_only.npz", X_test=X_test, y_test=y_test, features=feats)
print(f"[1] test data: {X_test.shape[0]} engines")

# %% 2) تنبؤات النماذج
preds = {}
if any(os.path.exists(p) for p in MODELS.values()):
    import torch
    from fl_common import GRUModel, DEVICE, predict
    for key, path in MODELS.items():
        if not os.path.exists(path):
            print(f"[2] {key}: skipped (no {path})")
            continue
        model = GRUModel(X_test.shape[2])
        model.load_state_dict(torch.load(path, map_location="cpu"))
        model.to(DEVICE)
        preds[key] = predict(model, X_test).astype("float32")
        rmse = float(np.sqrt(np.mean((preds[key] - y_test) ** 2)))
        print(f"[2] {key}: test RMSE = {rmse:.2f}  (لازم يطابق اللي طلع في التدريب)")
if preds:
    np.savez_compressed(f"{OUT}/data/predictions.npz", **preds)
else:
    print("[2] WARNING: مفيش نماذج، الصفحات اللي بتعتمد على التنبؤ مش هتشتغل على الاستضافة")

# %% 3) جدول المقدّر السريع
if os.path.exists(QUICK_MODEL):
    import joblib
    bundle = joblib.load(QUICK_MODEL)
    models, meta, sample = bundle["models"], bundle["meta"], bundle["sample"]
    cap = float(meta["rul_cap"])
    flights = np.arange(1, int(meta["cycle_max"]) + 51, dtype=float)
    STEP = 0.1
    temps = np.arange(meta["temp_min"] - 15, meta["temp_max"] + 15, STEP)
    grid_f, grid_t = np.meshgrid(flights, temps, indexing="ij")
    import pandas as pd
    X = pd.DataFrame({"cycle": grid_f.ravel(), "temp_c": grid_t.ravel()})[meta["features"]]
    q = {k: np.clip(models[k].predict(X), 0, cap).reshape(grid_f.shape).astype("float32") for k in ("q10", "q50", "q90")}
    np.savez_compressed(f"{OUT}/models/quick_grid.npz", flights=flights, temps=temps, **q,
                        meta_json=np.array(json.dumps(meta)),
                        s_cycle=np.asarray(sample["cycle"]), s_temp_c=np.asarray(sample["temp_c"], dtype="float32"),
                        s_rul=np.asarray(sample["rul"], dtype="float32"))
    # فحص: الجدول لازم يطابق النموذج (رحلات صحيحة زي التطبيق، وحرارة عشرية كأسوأ حالة)
    rng = np.random.default_rng(0)
    fr = rng.integers(1, int(meta["cycle_max"]) + 1, 3000).astype(float)
    tr = rng.uniform(meta["temp_min"], meta["temp_max"], 3000)
    i = np.clip(np.round(fr - flights[0]).astype(int), 0, len(flights) - 1)
    j = np.clip(np.round((tr - temps[0]) / STEP).astype(int), 0, len(temps) - 1)
    exact = np.clip(models["q50"].predict(pd.DataFrame({"cycle": fr, "temp_c": tr})[meta["features"]]), 0, cap)
    diff = np.abs(q["q50"][i, j] - exact)
    print(f"[3] quick grid {grid_f.shape}: mean |grid - model| = {diff.mean():.2f} flights, "
          f"99% under {np.percentile(diff, 99):.1f} (الفروق الكبيرة بتحصل بس على حدود تقسيم الشجرة)")
else:
    print(f"[3] skipped (no {QUICK_MODEL}): صفحة Quick Estimator مش هتشتغل على الاستضافة")

# %% 4) النتايج والتطبيق
for name in RESULT_FILES:
    src = f"results/{name}"
    if os.path.exists(src):
        shutil.copy(src, f"{OUT}/results/{name}")
    else:
        print(f"[4] missing {src} (الصفحة المقابلة هتعرض 'لا توجد نتائج')")
shutil.copy("app.py", f"{OUT}/app.py")
cfg = next((c for c in ("config.toml", ".streamlit/config.toml") if os.path.exists(c)), None)
if cfg:
    shutil.copy(cfg, f"{OUT}/.streamlit/config.toml")

# %% 5) requirements و README و .gitignore
open(f"{OUT}/requirements.txt", "w", encoding="utf-8").write(
    "streamlit>=1.40\nplotly>=5.20\npandas\nnumpy\n")
open(f"{OUT}/.gitignore", "w", encoding="utf-8").write("__pycache__/\n*.pyc\nvenv/\n.venv/\n.DS_Store\n")

central = json.load(open("results/central.json")) if os.path.exists("results/central.json") else None
local = json.load(open("results/local.json")) if os.path.exists("results/local.json") else None
fed = json.load(open("results/fedavg.json")) if os.path.exists("results/fedavg.json") else None
table = ""
if central and local and fed:
    table = ("\n| Method | Test RMSE (cycles) |\n|---|---|\n"
             f"| Local only (mean of clients) | {local['mean_test_rmse']:.2f} |\n"
             f"| Federated (FedAvg) | {fed['test_rmse']:.2f} |\n"
             f"| Centralized | {central['test_rmse']:.2f} |\n\n"
             "Single seed on NASA C-MAPSS FD001; differences below roughly 1 RMSE should not be over-interpreted.\n")
readme = f"""# EngineGuard AI

Privacy-preserving **predictive maintenance for aircraft engines** using **federated learning** on the NASA C-MAPSS turbofan dataset.
Several (simulated) airlines train one shared remaining-useful-life (RUL) model without sharing raw sensor data.

## What is inside
- **Fleet monitor**: predicted RUL per engine, severity levels and maintenance alerts.
- **Engine details**: gauge, recommended action and recent sensor behavior.
- **Quick estimator**: estimate remaining flights/hours from flights flown and turbine temperature.
- **Federated learning lab**: centralized vs local vs federated (FedAvg), FedAvg vs FedProx.
- **Security**: label poisoning and sign flipping vs Median, Trimmed Mean and Krum.
- **Privacy and efficiency**: differential privacy (DP-SGD), communication compression, effect of the number of clients.
- English and Arabic interface.

## Key results
{table if table else "Run the experiments to populate the results."}
## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Notes and limitations
- C-MAPSS is simulated data; real fleets may behave differently.
- Federated learning is simulated on one machine.
- Privacy budgets (epsilon) are per training window, not per engine.
- The quick estimator is a screening tool calibrated on the simulated engine, not an airworthiness decision.
- The hosted app serves precomputed predictions of the trained models on the C-MAPSS FD001 test set.

## Data and references
- A. Saxena and K. Goebel (2008), "Turbofan Engine Degradation Simulation Data Set", NASA Ames Prognostics Data Repository.
- McMahan et al., Communication-Efficient Learning of Deep Networks from Decentralized Data (FedAvg).
- Li et al., Federated Optimization in Heterogeneous Networks (FedProx).
"""
open(f"{OUT}/README.md", "w", encoding="utf-8").write(readme)

# %% ملخص
print("\n=== deploy/ ===")
total = 0
for root, _, files in os.walk(OUT):
    for f in sorted(files):
        path = os.path.join(root, f)
        size = os.path.getsize(path)
        total += size
        print(f"  {os.path.relpath(path, OUT):<42} {size / 1024:8.1f} KB")
print(f"  total: {total / 1024 / 1024:.2f} MB")
print("\nالخطوة الجاية: ارفع محتويات مجلد deploy على GitHub (راجع الخطوات في الرد).")

# -*- coding: utf-8 -*-
"""
المرحلة 2: تقسيم المحركات على عملاء (Non-IID) + تدريب كل عميل لوحده.
ده الحد الأدنى للأداء اللي الـ Federated Learning لازم يتفوق عليه.

التشغيل:  python train_local.py
محتاج: fl_common.py في نفس المجلد + ملف الـ .npz من المرحلة 1.
"""
import json
import os

import numpy as np
import torch
import matplotlib.pyplot as plt

from fl_common import (GRUModel, DEVICE, rmse, cmapss_score, predict, load_data,
                       select_engines, dirichlet_partition, describe_partition,
                       save_partition, train_model)

# %% الإعدادات
NPZ_FILE = "data/FD001_windows_w30.npz"
RESULTS_DIR = "results"
N_CLIENTS = 5
ALPHA = 0.5          # صغير = اختلاف أكبر بين العملاء (جرّب 0.1 و 0.5 و 5)
VAL_FRACTION = 0.2   # من محركات كل عميل
EPOCHS = 60
PATIENCE = 10
SEED = 42

os.makedirs(RESULTS_DIR, exist_ok=True)
np.random.seed(SEED)
torch.manual_seed(SEED)
print("Device:", DEVICE)

# %% 1) تحميل البيانات وتقسيم العملاء
X_all, y_all, units_all, X_test, y_test = load_data(NPZ_FILE)
n_features = X_all.shape[2]

clients = dirichlet_partition(units_all, N_CLIENTS, ALPHA, seed=SEED)
describe_partition(clients, units_all)

# نحفظ التقسيم عشان الـ FL يستخدم نفس العملاء بالظبط
part_path = f"{RESULTS_DIR}/partition_c{N_CLIENTS}_a{ALPHA}.json"
save_partition(clients, part_path)
print("اتحفظ التقسيم في:", part_path)

# %% 2) تدريب كل عميل لوحده
rng = np.random.default_rng(SEED)
results = []

for c, engines in clients.items():
    engines = rng.permutation(engines)
    n_val = max(1, int(len(engines) * VAL_FRACTION))
    val_eng, tr_eng = engines[:n_val], engines[n_val:]
    X_tr, y_tr = select_engines(X_all, y_all, units_all, tr_eng)
    X_val, y_val = select_engines(X_all, y_all, units_all, val_eng)

    print(f"\n--- عميل {c}: {len(tr_eng)} محرك تدريب / {len(val_eng)} validation "
          f"({len(X_tr)} نافذة) ---")
    torch.manual_seed(SEED + c)
    model = GRUModel(n_features)
    model, best_val = train_model(model, X_tr, y_tr, X_val, y_val,
                                  epochs=EPOCHS, patience=PATIENCE)

    pred = predict(model, X_test)
    r, s = rmse(y_test, pred), cmapss_score(y_test, pred)
    print(f"عميل {c} -> val RMSE {best_val:.2f} | Test RMSE {r:.2f} | Score {s:.0f}")
    results.append({"client": c, "engines": len(engines), "windows": int(len(X_tr)),
                    "val_rmse": best_val, "test_rmse": r, "test_score": s})

# %% 3) الملخص والمقارنة بالمركزي
mean_rmse = float(np.mean([r["test_rmse"] for r in results]))
mean_score = float(np.mean([r["test_score"] for r in results]))
print("\n=== التدريب المحلي (متوسط العملاء) ===")
print(f"Mean Test RMSE : {mean_rmse:.2f}")
print(f"Mean Test Score: {mean_score:.0f}")

central = None
if os.path.exists(f"{RESULTS_DIR}/central.json"):
    central = json.load(open(f"{RESULTS_DIR}/central.json", encoding="utf-8"))
    print(f"المركزي للمقارنة: RMSE {central['test_rmse']:.2f} | Score {central['test_score']:.0f}")

with open(f"{RESULTS_DIR}/local.json", "w", encoding="utf-8") as f:
    json.dump({"n_clients": N_CLIENTS, "alpha": ALPHA, "clients": results,
               "mean_test_rmse": mean_rmse, "mean_test_score": mean_score}, f, indent=2)

# %% 4) رسم
labels = [f"C{r['client']}\n({r['engines']} eng)" for r in results]
vals = [r["test_rmse"] for r in results]
plt.figure(figsize=(8, 4))
plt.bar(labels, vals, label="Local (كل عميل لوحده)")
if central:
    plt.axhline(central["test_rmse"], color="green", linestyle="--", label="Centralized")
plt.ylabel("Test RMSE")
plt.title(f"التدريب المحلي مقابل المركزي (alpha={ALPHA})")
plt.legend()
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/local_vs_central.png", dpi=150)
plt.show()

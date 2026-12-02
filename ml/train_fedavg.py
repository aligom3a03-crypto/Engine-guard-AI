# -*- coding: utf-8 -*-
"""
المرحلة 3: التعلم الاتحادي الأساسي (FedAvg) مكتوب يدوياً بـ PyTorch.
بيستخدم نفس العملاء ونفس بيانات التدريب بتاعة train_local.py، فالمقارنة عادلة.

التشغيل:  python train_fedavg.py
محتاج: fl_common.py + results/partition_c5_a0.5.json (اتولّد من train_local.py)
"""
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from fl_common import (GRUModel, DEVICE, rmse, cmapss_score, predict, load_data,
                       make_loader, select_engines, dirichlet_partition,
                       save_partition, load_partition)

# %% الإعدادات
NPZ_FILE = "data/FD001_windows_w30.npz"
RESULTS_DIR = "results"
MODEL_DIR = "models"
N_CLIENTS = 5
ALPHA = 0.5            # لازم يطابق اللي استخدمته في train_local.py
VAL_FRACTION = 0.2     # لازم يطابق train_local.py
ROUNDS = 30            # الخطة: 50 إلى 100. ابدأ بـ 30 عشان السرعة على CPU
LOCAL_EPOCHS = 3       # epochs لكل عميل في كل جولة
LR = 1e-3
BATCH = 256
SEED = 42

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
np.random.seed(SEED)
torch.manual_seed(SEED)
print("Device:", DEVICE)

# %% 1) البيانات والعملاء (نفس تقسيم train_local.py بالظبط)
X_all, y_all, units_all, X_test, y_test = load_data(NPZ_FILE)
n_features = X_all.shape[2]

part_path = f"{RESULTS_DIR}/partition_c{N_CLIENTS}_a{ALPHA}.json"
if os.path.exists(part_path):
    clients = load_partition(part_path)
else:
    clients = dirichlet_partition(units_all, N_CLIENTS, ALPHA, seed=SEED)
    save_partition(clients, part_path)

# نفس خطوات التقسيم train/val الموجودة في train_local.py (نفس الـ seed ونفس الترتيب)
rng = np.random.default_rng(SEED)
client_data = {}
val_X, val_y = [], []
for c, engines in clients.items():
    engines = rng.permutation(engines)
    n_val = max(1, int(len(engines) * VAL_FRACTION))
    val_eng, tr_eng = engines[:n_val], engines[n_val:]
    X_tr, y_tr = select_engines(X_all, y_all, units_all, tr_eng)
    Xv, yv = select_engines(X_all, y_all, units_all, val_eng)
    client_data[c] = (X_tr, y_tr)
    val_X.append(Xv)
    val_y.append(yv)
    print(f"عميل {c}: {len(tr_eng)} محرك تدريب | {len(X_tr)} نافذة")

# validation مجمّعة من كل العملاء (لاختيار أفضل جولة)
X_val, y_val = np.concatenate(val_X), np.concatenate(val_y)

# %% 2) دوال FedAvg
def local_update(model, global_state, X, y):
    """العميل بيبدأ من أوزان السيرفر ويدرّب LOCAL_EPOCHS على بياناته بس."""
    model.load_state_dict(global_state)
    model.train()
    loader = make_loader(X, y, BATCH, True)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    for _ in range(LOCAL_EPOCHS):
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def fedavg_aggregate(states, sizes):
    """متوسط مرجّح بحجم بيانات كل عميل (عدد النوافذ)."""
    total = float(sum(sizes))
    return {k: sum(s[k] * (n / total) for s, n in zip(states, sizes)) for k in states[0]}


def evaluate(model, state, X, y):
    model.load_state_dict(state)
    pred = predict(model, X)
    return rmse(y, pred), cmapss_score(y, pred)


# %% 3) التدريب الاتحادي
model = GRUModel(n_features).to(DEVICE)
global_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

history = {"round": [], "val_rmse": [], "test_rmse": [], "test_score": []}
best = {"val_rmse": float("inf"), "round": 0, "state": None}
t0 = time.time()

for rnd in range(1, ROUNDS + 1):
    states, sizes = [], []
    for c, (X_tr, y_tr) in client_data.items():          # كل العملاء بيشاركوا في كل جولة
        states.append(local_update(model, global_state, X_tr, y_tr))
        sizes.append(len(X_tr))
    global_state = fedavg_aggregate(states, sizes)

    v_rmse, _ = evaluate(model, global_state, X_val, y_val)
    t_rmse, t_score = evaluate(model, global_state, X_test, y_test)
    history["round"].append(rnd)
    history["val_rmse"].append(v_rmse)
    history["test_rmse"].append(t_rmse)
    history["test_score"].append(t_score)

    if v_rmse < best["val_rmse"]:
        best = {"val_rmse": v_rmse, "round": rnd,
                "state": {k: v.clone() for k, v in global_state.items()}}
    print(f"Round {rnd:02d}/{ROUNDS} | val RMSE {v_rmse:6.2f} | test RMSE {t_rmse:6.2f} "
          f"| test Score {t_score:7.0f} | {time.time() - t0:5.0f}s")

# %% 4) النتيجة النهائية (أفضل جولة حسب الـ validation، مش حسب الـ test)
b_rmse, b_score = evaluate(model, best["state"], X_test, y_test)
torch.save(best["state"], f"{MODEL_DIR}/fedavg_gru.pt")

print("\n=== النتيجة النهائية (FedAvg - FD001) ===")
print(f"أفضل جولة (حسب val): {best['round']} | val RMSE {best['val_rmse']:.2f}")
print(f"Test RMSE : {b_rmse:.2f}")
print(f"Test Score: {b_score:.0f}")

central = local = None
if os.path.exists(f"{RESULTS_DIR}/central.json"):
    central = json.load(open(f"{RESULTS_DIR}/central.json", encoding="utf-8"))
    print(f"\nالمركزي : RMSE {central['test_rmse']:.2f} | Score {central['test_score']:.0f}")
if os.path.exists(f"{RESULTS_DIR}/local.json"):
    local = json.load(open(f"{RESULTS_DIR}/local.json", encoding="utf-8"))
    print(f"المحلي  : RMSE {local['mean_test_rmse']:.2f} (متوسط) | Score {local['mean_test_score']:.0f}")
    print("\nمقارنة لكل عميل (نموذج FedAvg المشترك مقابل نموذج العميل لوحده):")
    for r in local["clients"]:
        diff = r["test_rmse"] - b_rmse
        print(f"  عميل {r['client']} ({r['engines']} محرك): محلي {r['test_rmse']:.2f} "
              f"-> اتحادي {b_rmse:.2f}  (تحسّن {diff:+.2f})")

with open(f"{RESULTS_DIR}/fedavg.json", "w", encoding="utf-8") as f:
    json.dump({"n_clients": N_CLIENTS, "alpha": ALPHA, "rounds": ROUNDS,
               "local_epochs": LOCAL_EPOCHS, "best_round": best["round"],
               "val_rmse": best["val_rmse"], "test_rmse": b_rmse, "test_score": b_score,
               "history": history}, f, indent=2)

# %% 5) رسم
plt.figure(figsize=(8, 4.5))
plt.plot(history["round"], history["test_rmse"], marker="o", label="FedAvg (test RMSE)")
if central:
    plt.axhline(central["test_rmse"], color="green", linestyle="--", label="Centralized")
if local:
    plt.axhline(local["mean_test_rmse"], color="red", linestyle="--", label="Local (متوسط)")
plt.xlabel("Round")
plt.ylabel("Test RMSE")
plt.title("أداء FedAvg عبر الجولات")
plt.legend()
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/fedavg_curve.png", dpi=150)
plt.show()

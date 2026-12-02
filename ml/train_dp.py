# -*- coding: utf-8 -*-
"""
الخصوصية التفاضلية في التعلم الاتحادي (DP-SGD بمكتبة Opacus).

الفكرة: كل عميل بيدرّب محلياً بـ DP-SGD، يعني:
  1) بيقص (clip) تدرّج كل عينة لحد أقصى MAX_GRAD_NORM
  2) بيضيف ضوضاء جاوسية بمقدار NOISE * MAX_GRAD_NORM
عشان الأوزان اللي بتتبعت للسيرفر متكشفش معلومة عن عينة بعينها (ده بيعالج "تسريب المعلومات من الأوزان").
بنحسب ميزانية الخصوصية epsilon (كل ما قلّت كل ما الخصوصية أقوى) ونرسم الدقة مقابلها.

التثبيت:  pip install opacus
التشغيل:  python train_dp.py
(الأول جرّب ROUNDS = 2 عشان تتأكد إنه شغال وتعرف الوقت.)
"""
import json
import math
import os
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

try:
    from opacus import PrivacyEngine
    from opacus.layers import DPGRU
    from opacus.accountants.analysis.rdp import compute_rdp, get_privacy_spent
except ImportError as e:
    raise SystemExit(f"Opacus مش متثبت أو الإصدار مش متوافق: {e}\nثبّته بـ: pip install opacus")

from fl_common import (GRUModel, DEVICE, rmse, cmapss_score, predict, load_data,
                       make_loader, select_engines, dirichlet_partition, save_partition)

warnings.filterwarnings("ignore")   # تحذيرات Opacus المعتادة (secure RNG وغيرها)

# %% الإعدادات
NPZ_FILE = "data/FD001_windows_w30.npz"
RESULTS_DIR = "results"
N_CLIENTS = 10
ALPHA = 1.0                              # نفس عملاء تجربة الهجمات
NOISE_LEVELS = [0.0, 0.5, 1.0, 2.0, 4.0]  # 0.0 = قص فقط من غير ضوضاء (بدون ضمان خصوصية)
MAX_GRAD_NORM = 1.0
DELTA = 1e-5
ROUNDS = 15                              # جرّب 2 الأول
LOCAL_EPOCHS = 2
LR = 1e-3
BATCH = 256
HIDDEN, LAYERS, DROPOUT = 64, 2, 0.2
SEED = 42
PARTITION_SEED = 42
OUT_FILE = f"{RESULTS_DIR}/dp.json"
CSV_FILE = f"{RESULTS_DIR}/dp_table.csv"

os.makedirs(RESULTS_DIR, exist_ok=True)
print("Device:", DEVICE)

X_all, y_all, units_all, X_test, y_test = load_data(NPZ_FILE)
n_features = X_all.shape[2]
clients = dirichlet_partition(units_all, N_CLIENTS, ALPHA, seed=PARTITION_SEED, min_engines=5)
save_partition(clients, f"{RESULTS_DIR}/partition_c{N_CLIENTS}_a{ALPHA}.json")
client_data = {c: select_engines(X_all, y_all, units_all, eng) for c, eng in clients.items()}
print("نوافذ كل عميل:", {c: len(v[0]) for c, v in client_data.items()})


# %% نموذج GRU متوافق مع Opacus (نفس البنية، بس بطبقة DPGRU)
class DPGRUModel(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.gru = DPGRU(n_features, HIDDEN, num_layers=LAYERS, batch_first=True, dropout=DROPOUT)
        self.head = nn.Sequential(nn.Linear(HIDDEN, 32), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(32, 1))

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1])


# %% دوال التدريب
def fedavg_aggregate(states, sizes):
    total = float(sum(sizes))
    return {k: sum(s[k] * (n / total) for s, n in zip(states, sizes)) for k in states[0]}


def local_update_plain(model, global_state, X, y):
    """تدريب عادي (من غير خصوصية)، للمرجع."""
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


def local_update_dp(global_state, X, y, noise):
    """DP-SGD: نموذج جديد كل جولة، بيبدأ من أوزان السيرفر وبيتلفّ بـ PrivacyEngine."""
    model = DPGRUModel(n_features).to(DEVICE)
    model.load_state_dict(global_state)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loader = make_loader(X, y, BATCH, True)
    engine = PrivacyEngine()
    model, optimizer, loader = engine.make_private(
        module=model, optimizer=optimizer, data_loader=loader,
        noise_multiplier=noise, max_grad_norm=MAX_GRAD_NORM)
    criterion = nn.MSELoss()
    for _ in range(LOCAL_EPOCHS):
        for xb, yb in loader:
            if len(xb) == 0:          # Poisson sampling ممكن يطلّع دفعة فاضية
                continue
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()
    return {k: v.detach().cpu().clone() for k, v in model._module.state_dict().items()}


def epsilon_for(noise, n_samples):
    """epsilon لعميل واحد بعد كل الجولات (حساب RDP). inf لو مفيش ضوضاء."""
    if noise <= 0:
        return float("inf")
    n_batches = math.ceil(n_samples / BATCH)
    q = 1.0 / n_batches                                   # نسبة الـ sampling
    steps = ROUNDS * LOCAL_EPOCHS * n_batches
    orders = [1 + x / 10.0 for x in range(1, 100)] + list(range(12, 64))
    rdp = compute_rdp(q=q, noise_multiplier=noise, steps=steps, orders=orders)
    eps, _ = get_privacy_spent(orders=orders, rdp=rdp, delta=DELTA)
    return float(eps)


def evaluate(model, state):
    model.load_state_dict(state)
    pred = predict(model, X_test)
    pred = np.nan_to_num(pred, nan=float(y_all.mean()))
    return rmse(y_test, pred), cmapss_score(y_test, pred)


def run_fl(noise):
    """noise=None -> FedAvg عادي. غير كده -> DP-SGD بمضاعف ضوضاء noise."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    plain = noise is None
    model = (GRUModel(n_features, HIDDEN, LAYERS, DROPOUT) if plain else DPGRUModel(n_features)).to(DEVICE)
    global_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    rmse_curve, score_curve = [], []
    t0 = time.time()
    for rnd in range(1, ROUNDS + 1):
        states, sizes = [], []
        for c, (X_tr, y_tr) in client_data.items():
            if plain:
                states.append(local_update_plain(model, global_state, X_tr, y_tr))
            else:
                states.append(local_update_dp(global_state, X_tr, y_tr, noise))
            sizes.append(len(X_tr))
        global_state = fedavg_aggregate(states, sizes)
        r, s = evaluate(model, global_state)
        rmse_curve.append(r)
        score_curve.append(s)
        print(f"   round {rnd:02d}/{ROUNDS} | test RMSE {r:6.2f} | {time.time() - t0:5.0f}s")
    eps = None if plain else max(epsilon_for(noise, len(v[0])) for v in client_data.values())
    return {"noise": noise, "epsilon": eps,
            "rmse_last5": float(np.mean(rmse_curve[-5:])), "score_last5": float(np.mean(score_curve[-5:])),
            "rmse_curve": rmse_curve, "minutes": (time.time() - t0) / 60}


# %% تشغيل التجارب (حفظ تدريجي واستكمال)
results = json.load(open(OUT_FILE, encoding="utf-8")) if os.path.exists(OUT_FILE) else {}
settings = [None] + NOISE_LEVELS            # None = من غير خصوصية
for i, noise in enumerate(settings, 1):
    key = f"noise_{noise}_r{ROUNDS}_e{LOCAL_EPOCHS}"
    label = "No DP" if noise is None else f"noise={noise}"
    if key in results:
        print(f"[{i}/{len(settings)}] {label} -> exists, skipped")
        continue
    print(f"\n[{i}/{len(settings)}] {label}")
    r = run_fl(noise)
    results[key] = r
    json.dump(results, open(OUT_FILE, "w", encoding="utf-8"), indent=1)
    eps_txt = "-" if r["epsilon"] is None else ("inf" if math.isinf(r["epsilon"]) else f"{r['epsilon']:.1f}")
    print(f"   => RMSE {r['rmse_last5']:.2f} | Score {r['score_last5']:.0f} | epsilon {eps_txt} | {r['minutes']:.1f} min")

# %% الجدول والرسم
rows = []
for r in results.values():
    if r["noise"] is None:
        name = "No DP (FedAvg)"
    elif r["noise"] == 0:
        name = "Clip only (no noise)"
    else:
        name = f"DP noise={r['noise']}"
    rows.append({"setting": name, "noise_multiplier": r["noise"], "epsilon": r["epsilon"],
                 "test_rmse": r["rmse_last5"], "test_score": r["score_last5"]})
df = pd.DataFrame(rows).sort_values("noise_multiplier", na_position="first")
df.to_csv(CSV_FILE, index=False)
print("\n=== Differential privacy: accuracy vs privacy (epsilon at delta=%g, worst client) ===" % DELTA)
print(df.round(2).to_string(index=False))

dp = df[df["noise_multiplier"].notna() & (df["noise_multiplier"] > 0)]
plt.figure(figsize=(7.5, 4.5))
plt.plot(dp["epsilon"], dp["test_rmse"], marker="o", label="DP-SGD")
base = df[df["noise_multiplier"].isna()]["test_rmse"]
clip = df[df["noise_multiplier"] == 0]["test_rmse"]
if len(base):
    plt.axhline(base.iloc[0], color="green", linestyle="--", label="No DP")
if len(clip):
    plt.axhline(clip.iloc[0], color="orange", linestyle=":", label="Clip only")
plt.xscale("log")
plt.xlabel("epsilon (smaller = stronger privacy)")
plt.ylabel("Test RMSE")
plt.title("Accuracy vs privacy budget")
plt.legend()
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/dp_tradeoff.png", dpi=150)
plt.show()

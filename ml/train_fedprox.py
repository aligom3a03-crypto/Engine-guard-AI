# -*- coding: utf-8 -*-
"""
المرحلة 4 (أ): مقارنة FedAvg مقابل FedProx على درجات اختلاف مختلفة بين العملاء (alpha).

FedProx = نفس FedAvg + حد في الخسارة بيمنع أوزان العميل من الابتعاد عن النموذج العام:
    loss = MSE + (mu / 2) * || w - w_global ||^2
مع mu = 0 بيرجع FedAvg بالظبط، فنستخدم نفس الكود للاتنين.

التشغيل:  python train_fedprox.py
محتاج: fl_common.py + ملف الـ .npz من المرحلة 1.
الكود بيحفظ كل تجربة أول ما تخلص، ولو وقفته (Ctrl+C) وشغّلته تاني بيكمّل من حيث وقف.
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
                       describe_partition, save_partition)

# %% الإعدادات
NPZ_FILE = "data/FD001_windows_w30.npz"
RESULTS_DIR = "results"
N_CLIENTS = 5
ALPHAS = [0.1, 0.5, 5.0]       # اختلاف كبير -> متوسط -> قريب من متجانس
MUS = [0.0, 0.01, 0.1]         # 0.0 = FedAvg، والباقي = FedProx بقوّة مختلفة
SEEDS = [42]                   # للتقرير زوّدها: [42, 43, 44] (الوقت هيتضاعف 3 مرات)
ROUNDS = 30
LOCAL_EPOCHS = 3
LR = 1e-3
BATCH = 256
VAL_FRACTION = 0.2
PARTITION_SEED = 42            # تقسيم العملاء ثابت لكل alpha، والـ seeds بتغيّر التدريب بس
OUT_FILE = f"{RESULTS_DIR}/fedprox_experiments.json"

os.makedirs(RESULTS_DIR, exist_ok=True)
print("Device:", DEVICE)

X_all, y_all, units_all, X_test, y_test = load_data(NPZ_FILE)
n_features = X_all.shape[2]


# %% دوال مساعدة
def prepare_clients(alpha):
    """تقسيم العملاء لـ alpha معيّن + train/val لكل عميل (نفس طريقة train_local.py)."""
    clients = dirichlet_partition(units_all, N_CLIENTS, alpha, seed=PARTITION_SEED)
    save_partition(clients, f"{RESULTS_DIR}/partition_c{N_CLIENTS}_a{alpha}.json")
    rng = np.random.default_rng(PARTITION_SEED)
    client_data, val_X, val_y = {}, [], []
    for c, engines in clients.items():
        engines = rng.permutation(engines)
        n_val = max(1, int(len(engines) * VAL_FRACTION))
        X_tr, y_tr = select_engines(X_all, y_all, units_all, engines[n_val:])
        Xv, yv = select_engines(X_all, y_all, units_all, engines[:n_val])
        client_data[c] = (X_tr, y_tr)
        val_X.append(Xv)
        val_y.append(yv)
    return clients, client_data, np.concatenate(val_X), np.concatenate(val_y)


def local_update(model, global_state, X, y, mu):
    model.load_state_dict(global_state)
    # نسخة ثابتة من أوزان السيرفر نقيس البُعد عنها (حد FedProx)
    global_params = [p.detach().clone() for p in model.parameters()]
    model.train()
    loader = make_loader(X, y, BATCH, True)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    for _ in range(LOCAL_EPOCHS):
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            if mu > 0:
                prox = sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), global_params))
                loss = loss + (mu / 2.0) * prox
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def fedavg_aggregate(states, sizes):
    total = float(sum(sizes))
    return {k: sum(s[k] * (n / total) for s, n in zip(states, sizes)) for k in states[0]}


def evaluate(model, state, X, y):
    model.load_state_dict(state)
    pred = predict(model, X)
    return rmse(y, pred), cmapss_score(y, pred)


def run_fl(client_data, X_val, y_val, mu, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = GRUModel(n_features).to(DEVICE)
    global_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    test_curve, best = [], {"val": float("inf"), "test_rmse": None, "test_score": None, "round": 0}

    for rnd in range(1, ROUNDS + 1):
        states, sizes = [], []
        for c, (X_tr, y_tr) in client_data.items():
            states.append(local_update(model, global_state, X_tr, y_tr, mu))
            sizes.append(len(X_tr))
        global_state = fedavg_aggregate(states, sizes)

        v_rmse, _ = evaluate(model, global_state, X_val, y_val)
        t_rmse, t_score = evaluate(model, global_state, X_test, y_test)
        test_curve.append(t_rmse)
        if v_rmse < best["val"]:    # نختار الجولة حسب الـ validation مش الـ test
            best = {"val": v_rmse, "test_rmse": t_rmse, "test_score": t_score, "round": rnd}

    return {"best_round": best["round"], "val_rmse": best["val"],
            "test_rmse": best["test_rmse"], "test_score": best["test_score"],
            "last5_rmse": float(np.mean(test_curve[-5:])),   # أثبت من رقم جولة واحدة
            "curve": test_curve}


def name(mu):
    return "FedAvg" if mu == 0 else f"FedProx(mu={mu})"


# %% تشغيل التجارب (مع حفظ تدريجي واستكمال)
results = json.load(open(OUT_FILE, encoding="utf-8")) if os.path.exists(OUT_FILE) else {}
total_runs = len(ALPHAS) * len(MUS) * len(SEEDS)
done = 0
t0 = time.time()

for alpha in ALPHAS:
    clients, client_data, X_val, y_val = prepare_clients(alpha)
    print(f"\n######## alpha = {alpha} ########")
    describe_partition(clients, units_all)
    for mu in MUS:
        for seed in SEEDS:
            key = f"a{alpha}_mu{mu}_s{seed}"
            done += 1
            if key in results:
                print(f"[{done}/{total_runs}] {key} -> موجودة (تخطّي)")
                continue
            r = run_fl(client_data, X_val, y_val, mu, seed)
            results[key] = {"alpha": alpha, "mu": mu, "seed": seed, **r}
            json.dump(results, open(OUT_FILE, "w", encoding="utf-8"), indent=1)
            print(f"[{done}/{total_runs}] {name(mu):<18} alpha={alpha:<4} seed={seed} | "
                  f"test RMSE {r['test_rmse']:.2f} (آخر 5 جولات: {r['last5_rmse']:.2f}) | "
                  f"Score {r['test_score']:.0f} | {time.time() - t0:.0f}s")

# %% جدول المقارنة
def stats(alpha, mu, field):
    vals = [r[field] for r in results.values() if r["alpha"] == alpha and r["mu"] == mu
            and r["seed"] in SEEDS]
    return (np.mean(vals), np.std(vals)) if vals else (np.nan, np.nan)


for field, title in [("test_rmse", "Test RMSE (أفضل جولة حسب val)"),
                     ("last5_rmse", "Test RMSE (متوسط آخر 5 جولات - الأثبت)"),
                     ("test_score", "Test Score")]:
    print(f"\n=== {title} | seeds: {SEEDS} ===")
    print(f"{'alpha':<8}" + "".join(f"{name(m):<22}" for m in MUS))
    for a in ALPHAS:
        row = f"{a:<8}"
        for m in MUS:
            mean, std = stats(a, m, field)
            row += (f"{mean:7.2f} ± {std:<5.2f}      " if field != "test_score"
                    else f"{mean:7.0f} ± {std:<5.0f}      ")
        print(row)

# %% رسم
fig, ax = plt.subplots(figsize=(9, 4.5))
width = 0.8 / len(MUS)
for i, m in enumerate(MUS):
    means = [stats(a, m, "last5_rmse")[0] for a in ALPHAS]
    errs = [stats(a, m, "last5_rmse")[1] for a in ALPHAS]
    ax.bar(np.arange(len(ALPHAS)) + i * width, means, width, yerr=errs, capsize=3, label=name(m))
ax.set_xticks(np.arange(len(ALPHAS)) + width * (len(MUS) - 1) / 2)
ax.set_xticklabels([f"alpha={a}" for a in ALPHAS])
ax.set_ylabel("Test RMSE (متوسط آخر 5 جولات)")
ax.set_title("FedAvg مقابل FedProx على درجات اختلاف مختلفة")
ax.legend()
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/fedprox_comparison.png", dpi=150)
plt.show()

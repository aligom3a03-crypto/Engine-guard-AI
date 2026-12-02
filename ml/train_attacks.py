# -*- coding: utf-8 -*-
"""
المرحلة 4 (ب): الهجمات والدفاعات في التعلم الاتحادي.

الهجمات (عميل أو أكتر خبيث):
  - label_poison : العميل بيدرّب على RUL معكوس (RUL' = 125 - RUL) فيتعلّم إن المحرك المعطوب سليم.
  - sign_flip    : العميل بيعكس تحديثه ويضخّمه (global - SCALE * update).

الدفاعات (طرق التجميع في السيرفر):
  - fedavg        : متوسط مرجّح عادي (من غير دفاع)
  - median        : الوسيط لكل بارامتر
  - trimmed_mean  : متوسط بعد قص أعلى وأقل قيم
  - krum          : يختار التحديث الأقرب لباقي التحديثات  (و multikrum لو ضفته في القائمة)

التشغيل:  python train_attacks.py
بيحفظ كل تجربة أول ما تخلص، ولو وقفته (Ctrl+C) وشغّلته تاني بيكمّل من حيث وقف.
"""
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from fl_common import (GRUModel, DEVICE, rmse, cmapss_score, predict, load_data,
                       make_loader, select_engines, dirichlet_partition,
                       describe_partition, save_partition)

# %% الإعدادات
NPZ_FILE = "data/FD001_windows_w30.npz"
RESULTS_DIR = "results"
N_CLIENTS = 10                 # 10 عملاء عشان نقدر نعمل 10% / 20% / 30% خبيثين
ALPHA = 1.0                    # درجة الاختلاف بين العملاء
ATTACKS = ["label_poison", "sign_flip"]
DEFENSES = ["fedavg", "median", "trimmed_mean", "krum"]   # ضيف "multikrum" لو عايز
MAL_COUNTS = [1, 2, 3]         # عدد العملاء الخبيثين (= 10% و 20% و 30%)
SEEDS = [42]
ROUNDS = 20
LOCAL_EPOCHS = 3
LR = 1e-3
BATCH = 256
SIGN_SCALE = 3.0               # قوة هجوم sign_flip
TRIM_BETA = 0.3                # نسبة القص من كل طرف في trimmed_mean (يتحمل لحد 30% خبيثين)
KRUM_F = 3                     # أقصى عدد خبيثين بيفترضه Krum
PARTITION_SEED = 42
OUT_FILE = f"{RESULTS_DIR}/attacks.json"
CSV_FILE = f"{RESULTS_DIR}/attacks_table.csv"

os.makedirs(RESULTS_DIR, exist_ok=True)
print("Device:", DEVICE)

# %% البيانات والعملاء
X_all, y_all, units_all, X_test, y_test = load_data(NPZ_FILE)
n_features = X_all.shape[2]
y_mean = float(y_all.mean())

clients = dirichlet_partition(units_all, N_CLIENTS, ALPHA, seed=PARTITION_SEED, min_engines=5)
save_partition(clients, f"{RESULTS_DIR}/partition_c{N_CLIENTS}_a{ALPHA}.json")
describe_partition(clients, units_all)

client_data = {c: select_engines(X_all, y_all, units_all, eng) for c, eng in clients.items()}


# %% دوال التجميع (Aggregators) - بتشتغل على متجهات numpy (n_clients, n_params)
def agg_fedavg(U, sizes):
    w = np.asarray(sizes, dtype=np.float64)
    return (U * (w / w.sum())[:, None]).sum(axis=0)


def agg_median(U, sizes):
    return np.median(U, axis=0)


def agg_trimmed_mean(U, sizes, beta=TRIM_BETA):
    n = len(U)
    k = min(int(beta * n), (n - 1) // 2)
    S = np.sort(U, axis=0)
    return S[k:n - k].mean(axis=0)


def _krum_scores(U, f):
    n = len(U)
    sq = ((U[:, None, :] - U[None, :, :]) ** 2).sum(axis=2)       # مسافات تربيعية بين كل زوج
    m = max(1, n - f - 2)                                          # عدد الجيران المحسوبين
    return np.array([np.sort(sq[i])[1:m + 1].sum() for i in range(n)])  # [0] هو العميل نفسه


def agg_krum(U, sizes, f=KRUM_F):
    return U[int(np.argmin(_krum_scores(U, f)))]


def agg_multikrum(U, sizes, f=KRUM_F):
    m = max(1, len(U) - f)
    chosen = np.argsort(_krum_scores(U, f))[:m]
    return U[chosen].mean(axis=0)


AGGREGATORS = {"fedavg": agg_fedavg, "median": agg_median, "trimmed_mean": agg_trimmed_mean,
               "krum": agg_krum, "multikrum": agg_multikrum}


# %% دوال FL
def flatten(state):
    return np.concatenate([v.cpu().numpy().ravel() for v in state.values()]).astype(np.float64)


def unflatten(vec, ref_state):
    out, i = {}, 0
    for k, v in ref_state.items():
        n = v.numel()
        out[k] = torch.tensor(vec[i:i + n].reshape(tuple(v.shape)), dtype=v.dtype)
        i += n
    return out


def local_update(model, global_state, X, y):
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


def evaluate(model, state):
    model.load_state_dict(state)
    pred = predict(model, X_test)
    # لو النموذج انهار (NaN) نعتبره بيتنبأ بالمتوسط، زي الـ Baseline
    pred = np.nan_to_num(pred, nan=y_mean, posinf=y_mean, neginf=y_mean)
    return rmse(y_test, pred), cmapss_score(y_test, pred)


def run_fl(attack, n_mal, defense, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    order = np.random.default_rng(PARTITION_SEED).permutation(N_CLIENTS)
    malicious = set(int(c) for c in order[:n_mal]) if attack != "none" else set()   # مجموعات متداخلة

    model = GRUModel(n_features).to(DEVICE)
    global_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    agg = AGGREGATORS[defense]
    rmse_curve, score_curve = [], []

    for rnd in range(1, ROUNDS + 1):
        g_vec = flatten(global_state)
        vecs, sizes = [], []
        for c, (X_tr, y_tr) in client_data.items():
            if c in malicious and attack == "label_poison":
                y_tr = 125.0 - y_tr                       # قلب الـ RUL: المعطوب يبان سليم
            state = local_update(model, global_state, X_tr, y_tr)
            v = flatten(state)
            if c in malicious and attack == "sign_flip":
                v = g_vec - SIGN_SCALE * (v - g_vec)      # عكس وتضخيم التحديث
            vecs.append(v)
            sizes.append(len(X_tr))
        new_vec = agg(np.stack(vecs), sizes)
        global_state = unflatten(new_vec, global_state)
        r, s = evaluate(model, global_state)
        rmse_curve.append(r)
        score_curve.append(s)

    return {"attack": attack, "n_malicious": n_mal, "malicious_pct": 100 * n_mal // N_CLIENTS,
            "defense": defense, "seed": seed,
            "rmse_last5": float(np.mean(rmse_curve[-5:])),
            "score_last5": float(np.mean(score_curve[-5:])),
            "rmse_curve": rmse_curve}


# %% تشغيل التجارب (حفظ تدريجي واستكمال)
jobs = [("none", 0, d) for d in DEFENSES]                          # 0% خبيثين (مرجع لكل دفاع)
jobs += [(a, k, d) for a in ATTACKS for k in MAL_COUNTS for d in DEFENSES]
results = json.load(open(OUT_FILE, encoding="utf-8")) if os.path.exists(OUT_FILE) else {}
total = len(jobs) * len(SEEDS)
done, t0 = 0, time.time()

for attack, k, defense in jobs:
    for seed in SEEDS:
        done += 1
        key = f"{attack}_k{k}_{defense}_s{seed}"
        if key in results:
            print(f"[{done}/{total}] {key} -> exists, skipped")
            continue
        r = run_fl(attack, k, defense, seed)
        results[key] = r
        json.dump(results, open(OUT_FILE, "w", encoding="utf-8"), indent=1)
        print(f"[{done}/{total}] {attack:<13} mal={r['malicious_pct']:>2}% {defense:<13} "
              f"| RMSE {r['rmse_last5']:7.2f} | Score {r['score_last5']:10.0f} | {time.time() - t0:.0f}s")

# %% الجداول النهائية
df = pd.DataFrame([r for r in results.values() if r["seed"] in SEEDS]).drop(columns=["rmse_curve"])
df = df.groupby(["attack", "malicious_pct", "defense"], as_index=False).agg(
    rmse=("rmse_last5", "mean"), rmse_std=("rmse_last5", "std"),
    score=("score_last5", "mean"))
df.to_csv(CSV_FILE, index=False)
print(f"\nSaved: {CSV_FILE}")

clean = df[df["attack"] == "none"].set_index("defense")["rmse"]
print("\n=== Clean (0% malicious): RMSE per defense ===")
print(clean.round(2).to_string())

for attack in ATTACKS:
    sub = df[df["attack"] == attack]
    print(f"\n=== {attack}: RMSE (rows = defense, cols = % malicious) ===")
    print(sub.pivot(index="defense", columns="malicious_pct", values="rmse").round(2).to_string())
    print(f"--- {attack}: Score ---")
    print(sub.pivot(index="defense", columns="malicious_pct", values="score").round(0).to_string())

# %% رسم
fig, axes = plt.subplots(1, len(ATTACKS), figsize=(6 * len(ATTACKS), 4.5), sharey=True)
axes = np.atleast_1d(axes)
for ax, attack in zip(axes, ATTACKS):
    for d in DEFENSES:
        c0 = df[(df["attack"] == "none") & (df["defense"] == d)]["rmse"]
        sub = df[(df["attack"] == attack) & (df["defense"] == d)].sort_values("malicious_pct")
        xs = [0] + sub["malicious_pct"].tolist()
        ys = (c0.tolist() if len(c0) else [np.nan]) + sub["rmse"].tolist()
        ax.plot(xs, ys, marker="o", label=d)
    ax.set_yscale("log")
    ax.set_title(f"Attack: {attack}")
    ax.set_xlabel("% malicious clients")
    ax.set_xticks([0] + sorted(df[df["attack"] == attack]["malicious_pct"].unique().tolist()))
axes[0].set_ylabel("Test RMSE (log scale)")
axes[-1].legend(title="Defense")
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/attacks_comparison.png", dpi=150)
plt.show()

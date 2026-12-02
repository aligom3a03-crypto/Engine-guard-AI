# -*- coding: utf-8 -*-
"""
تجربتين باقيين من خطة التجارب:

(أ) ضغط الاتصال: العميل بيبعت "التحديث" (الفرق عن النموذج العام) مضغوط بدل الأوزان الكاملة:
      - Quantization: 8-bit و 4-bit (بمقياس لكل كتلة من 256 قيمة)
      - Top-k: يبعت أكبر k% من القيم بس (مع Error Feedback: اللي اتشال بيتراكم ويتبعت بعدين)
    بنقيس حجم البيانات المرفوعة (MB) مقابل الدقة.

(ب) أثر عدد العملاء: كل شركة عندها 10 محركات، ونزوّد عدد الشركات المشاركة 1 ← 2 ← 3 ← 5 ← 7 ← 10.
    (شركة واحدة = تدريب محلي من غير تعاون). بنكرر بـ 3 seeds ونحسب المتوسط والانحراف.

التشغيل:  python train_extras.py
بيحفظ كل تجربة أول ما تخلص، ولو وقفته (Ctrl+C) وشغّلته تاني بيكمّل من حيث وقف.
"""
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from fl_common import (GRUModel, DEVICE, rmse, cmapss_score, predict, load_data,
                       make_loader, select_engines, dirichlet_partition)

# %% الإعدادات
NPZ_FILE = "data/FD001_windows_w30.npz"
RESULTS_DIR = "results"
RUN_COMPRESSION = True
RUN_CLIENTS = True

ROUNDS = 20
LOCAL_EPOCHS = 3
LR = 1e-3
BATCH = 256
PARTITION_SEED = 42

# (أ) ضغط الاتصال
COMM_CLIENTS, COMM_ALPHA = 10, 1.0            # نفس إعداد تجربة الهجمات
COMM_SEEDS = [42]
# (ب) عدد العملاء
CLIENT_COUNTS = [1, 2, 3, 5, 7, 10]
ENGINES_PER_CLIENT = 10
SCALING_SEEDS = [42, 43, 44]

os.makedirs(RESULTS_DIR, exist_ok=True)
print("Device:", DEVICE)
X_all, y_all, units_all, X_test, y_test = load_data(NPZ_FILE)
n_features = X_all.shape[2]
y_mean = float(y_all.mean())


# %% أدوات FL (مشتركة)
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
    pred = np.nan_to_num(predict(model, X_test), nan=y_mean)
    return rmse(y_test, pred), cmapss_score(y_test, pred)


# %% الضواغط (Compressors): encode(delta, client_id) -> (delta بعد فك الضغط, عدد البايتات المبعوتة)
class Identity:
    def encode(self, d, cid):
        return d, d.size * 4                              # float32 كامل


class BlockQuant:
    def __init__(self, bits, block=256):
        self.bits, self.block = bits, block

    def encode(self, d, cid):
        n, B = d.size, self.block
        x = np.pad(d, (0, (-n) % B)).reshape(-1, B)
        qmax = 2 ** (self.bits - 1) - 1
        scale = np.abs(x).max(axis=1, keepdims=True) / qmax
        scale[scale == 0] = 1.0
        q = np.clip(np.round(x / scale), -qmax, qmax)
        dec = (q * scale).ravel()[:n]
        return dec, math.ceil(n * self.bits / 8) + 4 * x.shape[0]   # القيم + scale لكل كتلة


class TopK:
    def __init__(self, frac, error_feedback=True):
        self.frac, self.ef, self.res = frac, error_feedback, {}

    def encode(self, d, cid):
        x = d + self.res.get(cid, 0.0) if self.ef else d
        k = max(1, int(self.frac * x.size))
        idx = np.argpartition(np.abs(x), -k)[-k:]
        dec = np.zeros_like(x)
        dec[idx] = x[idx]
        if self.ef:
            self.res[cid] = x - dec                       # اللي اتشال يتراكم للجولة الجاية
        return dec, k * 8                                  # 4 بايت قيمة + 4 بايت فهرس


def run_fl(client_data, make_compressor, seed):
    """FedAvg مرجّح بحجم البيانات، مع ضغط تحديثات العملاء. client_data = قائمة (X, y)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    comp = make_compressor()
    model = GRUModel(n_features).to(DEVICE)
    g_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    total_bytes, r_curve, s_curve = 0, [], []
    for rnd in range(1, ROUNDS + 1):
        g_vec = flatten(g_state)
        deltas, sizes = [], []
        for cid, (X, y) in enumerate(client_data):
            d = flatten(local_update(model, g_state, X, y)) - g_vec
            dec, nbytes = comp.encode(d, cid)
            total_bytes += nbytes
            deltas.append(dec)
            sizes.append(len(X))
        w = np.asarray(sizes, dtype=np.float64)
        w /= w.sum()
        g_state = unflatten(g_vec + (np.stack(deltas) * w[:, None]).sum(axis=0), g_state)
        r, s = evaluate(model, g_state)
        r_curve.append(r)
        s_curve.append(s)
    return {"rmse_last5": float(np.mean(r_curve[-5:])), "score_last5": float(np.mean(s_curve[-5:])),
            "upload_mb": total_bytes / 1e6, "rmse_curve": r_curve}


def load_results(path):
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}


def save_results(res, path):
    json.dump(res, open(path, "w", encoding="utf-8"), indent=1)


t0 = time.time()

# %% (أ) ضغط الاتصال
if RUN_COMPRESSION:
    print("\n################ (أ) Communication compression ################")
    clients = dirichlet_partition(units_all, COMM_CLIENTS, COMM_ALPHA, seed=PARTITION_SEED, min_engines=5)
    comm_data = [select_engines(X_all, y_all, units_all, eng) for eng in clients.values()]
    methods = {
        "Full (float32)": lambda: Identity(),
        "Quantization 8-bit": lambda: BlockQuant(8),
        "Quantization 4-bit": lambda: BlockQuant(4),
        "Top-k 10% + EF": lambda: TopK(0.10),
        "Top-k 1% + EF": lambda: TopK(0.01),
    }
    comm_path = f"{RESULTS_DIR}/compression.json"
    comm = load_results(comm_path)
    for i, (name, factory) in enumerate(methods.items(), 1):
        for seed in COMM_SEEDS:
            key = f"{name}_s{seed}_r{ROUNDS}"
            if key in comm:
                print(f"[{i}/{len(methods)}] {name} -> exists, skipped")
                continue
            r = run_fl(comm_data, factory, seed)
            comm[key] = {"method": name, "seed": seed, **r}
            save_results(comm, comm_path)
            print(f"[{i}/{len(methods)}] {name:<20} | upload {r['upload_mb']:8.1f} MB | "
                  f"RMSE {r['rmse_last5']:.2f} | Score {r['score_last5']:.0f} | {time.time() - t0:.0f}s")

    rows = [v for k, v in comm.items() if k.endswith(f"_r{ROUNDS}") and v["method"] in methods]
    cdf = pd.DataFrame(rows).groupby("method", sort=False, as_index=False).agg(
        upload_mb=("upload_mb", "mean"), rmse=("rmse_last5", "mean"), score=("score_last5", "mean"))
    full_mb = cdf.loc[cdf["method"] == "Full (float32)", "upload_mb"].iloc[0]
    cdf["compression_x"] = full_mb / cdf["upload_mb"]
    cdf.to_csv(f"{RESULTS_DIR}/compression_table.csv", index=False)
    print("\n=== Communication cost vs accuracy (total upload over %d rounds, all clients) ===" % ROUNDS)
    print(cdf.round(2).to_string(index=False))

    plt.figure(figsize=(7.5, 4.5))
    for _, r in cdf.iterrows():
        plt.scatter(r["upload_mb"], r["rmse"], s=70)
        plt.annotate(r["method"], (r["upload_mb"], r["rmse"]), textcoords="offset points", xytext=(6, 6), fontsize=8)
    plt.xscale("log")
    plt.xlabel("Total upload (MB, log scale)")
    plt.ylabel("Test RMSE")
    plt.title("Communication cost vs accuracy")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/compression_tradeoff.png", dpi=150)

# %% (ب) أثر عدد العملاء
if RUN_CLIENTS:
    print("\n################ (ب) Effect of the number of clients ################")
    scale_path = f"{RESULTS_DIR}/clients_scaling.json"
    scale = load_results(scale_path)
    unique_units = np.unique(units_all)
    n_groups = max(CLIENT_COUNTS)
    jobs = [(k, s) for k in CLIENT_COUNTS for s in SCALING_SEEDS]
    for i, (k, seed) in enumerate(jobs, 1):
        key = f"k{k}_s{seed}_r{ROUNDS}"
        if key in scale:
            print(f"[{i}/{len(jobs)}] {key} -> exists, skipped")
            continue
        perm = np.random.default_rng(seed).permutation(unique_units)       # ترتيب مختلف لكل seed
        groups = np.array_split(perm[:n_groups * ENGINES_PER_CLIENT], n_groups)
        data = [select_engines(X_all, y_all, units_all, g) for g in groups[:k]]   # أول k شركات
        r = run_fl(data, lambda: Identity(), seed)
        scale[key] = {"n_clients": k, "seed": seed, **r}
        save_results(scale, scale_path)
        print(f"[{i}/{len(jobs)}] clients={k:<2} seed={seed} | RMSE {r['rmse_last5']:.2f} | "
              f"Score {r['score_last5']:.0f} | {time.time() - t0:.0f}s")

    sdf = pd.DataFrame(list(scale.values()))
    sdf = sdf[sdf["seed"].isin(SCALING_SEEDS) & sdf["n_clients"].isin(CLIENT_COUNTS)]
    sdf = sdf.groupby("n_clients", as_index=False).agg(
        rmse_mean=("rmse_last5", "mean"), rmse_std=("rmse_last5", "std"), score_mean=("score_last5", "mean"))
    sdf["engines_total"] = sdf["n_clients"] * ENGINES_PER_CLIENT
    sdf.to_csv(f"{RESULTS_DIR}/clients_scaling.csv", index=False)
    print("\n=== Effect of the number of clients (each client = %d engines; 1 client = local only) ===" % ENGINES_PER_CLIENT)
    print(sdf.round(2).to_string(index=False))

    plt.figure(figsize=(7.5, 4.5))
    plt.errorbar(sdf["n_clients"], sdf["rmse_mean"], yerr=sdf["rmse_std"].fillna(0), marker="o", capsize=4)
    plt.xlabel("Number of participating clients")
    plt.ylabel("Test RMSE (mean ± std over seeds)")
    plt.title("More companies -> better shared model")
    plt.xticks(sdf["n_clients"])
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/clients_scaling.png", dpi=150)

plt.show()

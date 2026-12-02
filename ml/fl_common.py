# -*- coding: utf-8 -*-
"""
أدوات مشتركة بين التدريب المحلي (train_local.py) والاتحادي (المرحلة الجاية).
النموذج والمقاييس وتقسيم العملاء هنا، عشان كل التجارب تستخدم نفس الحاجة.
"""
import copy
import json
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

RUL_CAP = 125
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- النموذج
class GRUModel(nn.Module):
    def __init__(self, n_features, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, num_layers=layers,
                          batch_first=True, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 1)
        )

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1])


# ---------------------------------------------------------------- المقاييس
def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_pred) - np.asarray(y_true)) ** 2)))


def cmapss_score(y_true, y_pred):
    d = np.asarray(y_pred) - np.asarray(y_true)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


@torch.no_grad()
def predict(model, X):
    model.eval()
    preds = []
    for i in range(0, len(X), 1024):
        xb = torch.tensor(X[i:i + 1024]).to(DEVICE)
        preds.append(model(xb).cpu().numpy())
    return np.clip(np.concatenate(preds).ravel() * RUL_CAP, 0, RUL_CAP)


# ---------------------------------------------------------------- البيانات
def load_data(npz_file):
    d = np.load(npz_file, allow_pickle=True)
    return d["X_train"], d["y_train"], d["units_train"], d["X_test"], d["y_test"]


def make_loader(X, y, batch=256, shuffle=True):
    ds = TensorDataset(torch.tensor(X), torch.tensor(y / RUL_CAP).unsqueeze(1))
    return DataLoader(ds, batch_size=batch, shuffle=shuffle)


def select_engines(X, y, units, engine_ids):
    mask = np.isin(units, list(engine_ids))
    return X[mask], y[mask]


# ---------------------------------------------------------------- تقسيم العملاء (Non-IID)
def dirichlet_partition(units, n_clients=5, alpha=0.5, n_bins=3, seed=42, min_engines=6):
    """
    يوزع المحركات على العملاء بشكل غير متجانس:
      1) نصنّف المحركات حسب عمرها (قصير / متوسط / طويل) - عدد النوافذ يتناسب مع العمر.
      2) لكل فئة نسحب توزيع Dirichlet(alpha) يحدد نصيب كل عميل منها.
    alpha صغير (0.1) = اختلاف كبير بين العملاء، alpha كبير (10) = قريب من IID.
    بيرجع dict: رقم العميل -> قائمة أرقام المحركات.
    """
    unique_units, counts = np.unique(units, return_counts=True)
    order = np.argsort(counts)                       # من الأقصر للأطول
    bins = np.array_split(unique_units[order], n_bins)

    for attempt in range(1000):
        rng = np.random.default_rng(seed + attempt)
        clients = {c: [] for c in range(n_clients)}
        for b in bins:
            b = rng.permutation(b)
            props = rng.dirichlet(alpha * np.ones(n_clients))
            cuts = (np.cumsum(props) * len(b)).astype(int)[:-1]
            for c, part in enumerate(np.split(b, cuts)):
                clients[c].extend(int(u) for u in part)
        if min(len(v) for v in clients.values()) >= min_engines:
            return clients
    raise RuntimeError("مش قادر أوزع المحركات بالشروط دي. زوّد alpha أو قلّل n_clients أو min_engines.")


def describe_partition(clients, units):
    unique_units, counts = np.unique(units, return_counts=True)
    life = dict(zip(unique_units.tolist(), counts.tolist()))   # عدد النوافذ كمقياس للعمر
    print(f"{'عميل':<6}{'محركات':<10}{'نوافذ':<10}{'متوسط العمر (نوافذ)':<20}")
    for c, eng in clients.items():
        w = [life[u] for u in eng]
        print(f"{c:<6}{len(eng):<10}{sum(w):<10}{np.mean(w):<20.1f}")


def save_partition(clients, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({str(c): v for c, v in clients.items()}, f)


def load_partition(path):
    with open(path, encoding="utf-8") as f:
        return {int(c): v for c, v in json.load(f).items()}


# ---------------------------------------------------------------- التدريب
def train_model(model, X_tr, y_tr, X_val, y_val, epochs=60, lr=1e-3,
                batch=256, patience=10, verbose=False):
    """تدريب عادي مع Early Stopping. بيرجّع النموذج بأفضل أوزان وأفضل val RMSE."""
    model.to(DEVICE)
    loader = make_loader(X_tr, y_tr, batch, True)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_val, best_state, bad = float("inf"), None, 0

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        val = rmse(y_val, predict(model, X_val))
        if verbose:
            print(f"  epoch {epoch:02d} | val RMSE {val:6.2f}")
        if val < best_val:
            best_val, best_state, bad = val, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, best_val

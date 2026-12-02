# -*- coding: utf-8 -*-
"""
النموذج المركزي (Centralized Baseline) - GRU
بيحمّل الـ .npz الناتج من المرحلة 1، ويدرّب على كل الداتا مع بعض،
ويسجّل RMSE وScore على بيانات الاختبار (الحد الأعلى للأداء اللي FL هيتقارن بيه).

التثبيت:  pip install torch
التشغيل:  python train_central.py
"""

# %% 0) الإعدادات
import json
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

DATA_DIR = "data"
NPZ_FILE = f"{DATA_DIR}/FD001_windows_w30.npz"   # لازم يطابق SUBSET و WINDOW في المرحلة 1
MODEL_DIR = "models"
RESULTS_DIR = "results"

RUL_CAP = 125
HIDDEN = 64
LAYERS = 2
DROPOUT = 0.2
LR = 1e-3
BATCH = 256
EPOCHS = 60
PATIENCE = 10          # وقف التدريب لو الـ validation مبقاش يتحسن
VAL_FRACTION = 0.2     # نسبة المحركات المخصصة للـ validation
SEED = 42

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# %% 1) تحميل البيانات
d = np.load(NPZ_FILE, allow_pickle=True)
X_all, y_all, units_all = d["X_train"], d["y_train"], d["units_train"]
X_test, y_test = d["X_test"], d["y_test"]
n_features = X_all.shape[2]
print("X_train:", X_all.shape, "| X_test:", X_test.shape, "| features:", n_features)

# %% 2) تقسيم train/validation حسب المحرك (مش حسب النافذة!)
# لو قسمنا النوافذ عشوائياً، نوافذ من نفس المحرك هتبقى في الاتنين = تسريب بيانات.
unique_units = np.unique(units_all)
rng = np.random.default_rng(SEED)
rng.shuffle(unique_units)
n_val = int(len(unique_units) * VAL_FRACTION)
val_units = set(unique_units[:n_val])
val_mask = np.array([u in val_units for u in units_all])

X_tr, y_tr = X_all[~val_mask], y_all[~val_mask]
X_val, y_val = X_all[val_mask], y_all[val_mask]
print(f"train windows: {len(X_tr)} | val windows: {len(X_val)} "
      f"({len(unique_units) - n_val} / {n_val} محرك)")


def to_loader(X, y, shuffle):
    # نقسم الـ RUL على 125 عشان الـ target يبقى بين 0 و 1 (تدريب أثبت)
    ds = TensorDataset(torch.tensor(X), torch.tensor(y / RUL_CAP).unsqueeze(1))
    return DataLoader(ds, batch_size=BATCH, shuffle=shuffle)


train_loader = to_loader(X_tr, y_tr, True)
val_loader = to_loader(X_val, y_val, False)

# %% 3) النموذج
class GRUModel(nn.Module):
    def __init__(self, n_features, hidden=HIDDEN, layers=LAYERS, dropout=DROPOUT):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, num_layers=layers,
                          batch_first=True, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 1)
        )

    def forward(self, x):
        out, _ = self.gru(x)           # (batch, time, hidden)
        return self.head(out[:, -1])   # نستخدم آخر خطوة زمنية فقط


model = GRUModel(n_features).to(device)
print("عدد البارامترات:", sum(p.numel() for p in model.parameters()))

# %% 4) دوال التقييم
def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_pred) - np.asarray(y_true)) ** 2)))


def cmapss_score(y_true, y_pred):
    """يعاقب التنبؤ المتأخر (d>0) أكثر من المبكر."""
    d = np.asarray(y_pred) - np.asarray(y_true)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


@torch.no_grad()
def predict(model, X):
    model.eval()
    preds = []
    for i in range(0, len(X), 1024):
        xb = torch.tensor(X[i:i + 1024]).to(device)
        preds.append(model(xb).cpu().numpy())
    return np.clip(np.concatenate(preds).ravel() * RUL_CAP, 0, RUL_CAP)


# %% 5) التدريب مع Early Stopping
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=4)

best_val, best_epoch, bad = float("inf"), 0, 0
best_path = f"{MODEL_DIR}/central_gru.pt"
history = {"train_rmse": [], "val_rmse": []}

for epoch in range(1, EPOCHS + 1):
    model.train()
    total, n = 0.0, 0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += loss.item() * len(xb)
        n += len(xb)
    train_rmse = np.sqrt(total / n) * RUL_CAP
    val_rmse = rmse(y_val, predict(model, X_val))
    scheduler.step(val_rmse)
    history["train_rmse"].append(train_rmse)
    history["val_rmse"].append(val_rmse)
    print(f"Epoch {epoch:02d} | train RMSE {train_rmse:6.2f} | val RMSE {val_rmse:6.2f}")

    if val_rmse < best_val:
        best_val, best_epoch, bad = val_rmse, epoch, 0
        torch.save(model.state_dict(), best_path)
    else:
        bad += 1
        if bad >= PATIENCE:
            print(f"Early stopping (أفضل epoch: {best_epoch})")
            break

# %% 6) التقييم النهائي على بيانات الاختبار
model.load_state_dict(torch.load(best_path, map_location=device))
pred_test = predict(model, X_test)
test_rmse = rmse(y_test, pred_test)
test_score = cmapss_score(y_test, pred_test)
print("\n=== النتيجة النهائية (Centralized GRU - FD001) ===")
print(f"Best epoch: {best_epoch} | Val RMSE: {best_val:.2f}")
print(f"Test RMSE : {test_rmse:.2f}")
print(f"Test Score: {test_score:.0f}")

with open(f"{RESULTS_DIR}/central.json", "w", encoding="utf-8") as f:
    json.dump({"model": "GRU", "subset": "FD001", "best_epoch": best_epoch,
               "val_rmse": best_val, "test_rmse": test_rmse, "test_score": test_score}, f, indent=2)
np.save(f"{RESULTS_DIR}/central_test_pred.npy", pred_test)

# %% 7) رسومات
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history["train_rmse"], label="train")
axes[0].plot(history["val_rmse"], label="val")
axes[0].set_title("RMSE عبر الـ epochs")
axes[0].set_xlabel("epoch")
axes[0].legend()

order = np.argsort(y_test)   # نرتب المحركات حسب الـ RUL الحقيقي
axes[1].plot(y_test[order], label="Actual")
axes[1].plot(pred_test[order], label="Predicted")
axes[1].set_title("RUL الحقيقي مقابل المتوقع (محركات الاختبار)")
axes[1].set_xlabel("engine (مرتبة)")
axes[1].set_ylabel("RUL")
axes[1].legend()
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/central_plots.png", dpi=150)
plt.show()

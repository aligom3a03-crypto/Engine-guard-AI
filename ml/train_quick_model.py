# -*- coding: utf-8 -*-
"""
المقدّر السريع (Quick Estimator): توقّع الصيانة من مدخلات بسيطة.

المدخلات:
  - عدد الرحلات منذ آخر Overhaul  (في C-MAPSS كل دورة = رحلة)
  - درجة الحرارة: حساس T50 = حرارة مخرج التوربين المنخفض (LPT)، أقرب حساس في الداتا لـ EGT
  - ساعات التشغيل: C-MAPSS مفيهاش ساعات، فمش بتدخل النموذج. التطبيق بيستخدمها لتحويل
    "الرحلات المتبقية" إلى "ساعات متبقية" بمتوسط ساعات الرحلة للمحرك (ساعات ÷ رحلات).

النموذج: Gradient Boosting بقيود رتابة (الـ RUL ما يزيدش لما الرحلات أو الحرارة تزيد)،
بيطلّع تقدير (الوسيط) ومدى 10% إلى 90%.

التشغيل:  python train_quick_model.py
محتاج: data/train_FD001.txt و test_FD001.txt و RUL_FD001.txt  (+ scikit-learn و joblib)
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

# %% الإعدادات
DATA_DIR = "data"
SUBSET = "FD001"
RUL_CAP = 125
TEMP_SENSOR = "s4"            # T50: LPT outlet temperature (بالرانكين في الداتا)
SEED = 42
MODEL_PATH = "models/quick_model.joblib"
RESULT_PATH = "results/quick_model.json"
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

COLS = ["unit", "cycle", "setting1", "setting2", "setting3"] + [f"s{i}" for i in range(1, 22)]


def rankine_to_c(r):
    return (np.asarray(r, dtype=float) - 491.67) / 1.8


# %% 1) البيانات
train = pd.read_csv(f"{DATA_DIR}/train_{SUBSET}.txt", sep=r"\s+", header=None, names=COLS)
test = pd.read_csv(f"{DATA_DIR}/test_{SUBSET}.txt", sep=r"\s+", header=None, names=COLS)
rul_test = pd.read_csv(f"{DATA_DIR}/RUL_{SUBSET}.txt", sep=r"\s+", header=None, names=["RUL"])

train["RUL"] = (train.groupby("unit")["cycle"].transform("max") - train["cycle"]).clip(upper=RUL_CAP)
train["temp_c"] = rankine_to_c(train[TEMP_SENSOR])

# اختبار "لقطة": آخر قراءة لكل محرك فقط (زي ما المستخدم هيدخل رقمين في التطبيق)
snap = test.sort_values(["unit", "cycle"]).groupby("unit").tail(1).reset_index(drop=True)
snap["temp_c"] = rankine_to_c(snap[TEMP_SENSOR])
y_test = np.clip(rul_test["RUL"].values, None, RUL_CAP).astype(float)
assert len(snap) == len(y_test), "عدد محركات الاختبار لازم يساوي عدد صفوف RUL"

FEATURES = ["cycle", "temp_c"]
print(f"train rows: {len(train)} | engines: {train['unit'].nunique()} | "
      f"temp range (C): {train['temp_c'].min():.0f} to {train['temp_c'].max():.0f}")


# %% 2) النموذج
def make_model(quantile, n_features):
    return HistGradientBoostingRegressor(
        loss="quantile", quantile=quantile, max_iter=250, learning_rate=0.05, max_depth=3,
        min_samples_leaf=60, l2_regularization=1.0, monotonic_cst=[-1] * n_features,
        early_stopping=False, random_state=SEED)


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def cmapss_score(y_true, y_pred):
    d = np.asarray(y_pred) - np.asarray(y_true)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def predict(model, X):
    return np.clip(model.predict(X), 0, RUL_CAP)


# %% 3) المقارنة: متوسط ثابت / رحلات فقط / رحلات + حرارة
y_tr = train["RUL"].values
groups = train["unit"].values
configs = {"Mean baseline": None, "Flights only": ["cycle"], "Flights + temperature": FEATURES}
rows = []
for name, feats in configs.items():
    if feats is None:
        rows.append({"model": name, "cv_rmse": rmse(y_tr, np.full_like(y_tr, y_tr.mean())),
                     "test_rmse": rmse(y_test, np.full_like(y_test, y_tr.mean())),
                     "test_score": cmapss_score(y_test, np.full_like(y_test, y_tr.mean()))})
        continue
    cv = []
    for tr_idx, va_idx in GroupKFold(n_splits=5).split(train, y_tr, groups):     # التقسيم حسب المحرك
        m = make_model(0.5, len(feats)).fit(train.iloc[tr_idx][feats], y_tr[tr_idx])
        cv.append(rmse(y_tr[va_idx], predict(m, train.iloc[va_idx][feats])))
    m = make_model(0.5, len(feats)).fit(train[feats], y_tr)
    pred = predict(m, snap[feats])
    rows.append({"model": name, "cv_rmse": float(np.mean(cv)),
                 "test_rmse": rmse(y_test, pred), "test_score": cmapss_score(y_test, pred)})
table = pd.DataFrame(rows)
print("\n=== Quick estimator vs baselines (test = last reading of each of the test engines) ===")
print(table.round(2).to_string(index=False))

# %% 4) النموذج النهائي: وسيط + مدى 10% إلى 90%
final = {f"q{int(q * 100)}": make_model(q, 2).fit(train[FEATURES], y_tr) for q in (0.1, 0.5, 0.9)}
p10, p50, p90 = (predict(final[k], snap[FEATURES]) for k in ("q10", "q50", "q90"))
p10, p90 = np.minimum(p10, p50), np.maximum(p90, p50)        # نضمن الترتيب
coverage = float(np.mean((y_test >= p10) & (y_test <= p90)))
width = float(np.mean(p90 - p10))
print(f"\nInterval 10%-90%: coverage on test = {coverage * 100:.0f}% (target ~80%) | mean width = {width:.0f} flights")

# %% 5) الحفظ
rng = np.random.default_rng(SEED)
idx = rng.choice(len(train), size=min(2500, len(train)), replace=False)
meta = {
    "features": FEATURES, "temp_sensor": TEMP_SENSOR, "rul_cap": RUL_CAP,
    "cycle_max": int(train["cycle"].max()),
    "temp_min": float(train["temp_c"].quantile(0.01)), "temp_max": float(train["temp_c"].quantile(0.99)),
    "mean_life": float(train.groupby("unit")["cycle"].max().mean()),
    "metrics": table.to_dict(orient="records"),
    "interval_coverage": coverage, "interval_width": width,
}
joblib.dump({"models": final, "meta": meta,
             "sample": {"cycle": train["cycle"].values[idx], "temp_c": train["temp_c"].values[idx], "rul": y_tr[idx]}},
            MODEL_PATH)
json.dump(meta, open(RESULT_PATH, "w", encoding="utf-8"), indent=1)
print(f"\nSaved: {MODEL_PATH} and {RESULT_PATH}")

# -*- coding: utf-8 -*-
"""
المرحلة 1: تحميل C-MAPSS + المعالجة المسبقة + النوافذ الزمنية
شغّله في Google Colab (كل "# %%" يمثل خلية منفصلة).

الملفات المطلوبة (من Kaggle أو NASA) في مجلد DATA_DIR:
    train_FD001.txt  test_FD001.txt  RUL_FD001.txt
"""

# %% 0) الإعدادات
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

DATA_DIR = "/content/CMAPSS"   # غيّر المسار حسب مكان الملفات
SUBSET = "FD001"               # ابدأ بـ FD001 فقط
WINDOW = 30                    # طول النافذة الزمنية (30 إلى 50)
RUL_CAP = 125                  # سقف الـ RUL
SEED = 42
np.random.seed(SEED)

# %% 1) تحميل البيانات
# كل ملف 26 عمود بدون header: رقم المحرك، الدورة، 3 إعدادات تشغيل، 21 حساس
SETTINGS = ["setting1", "setting2", "setting3"]
SENSORS = [f"s{i}" for i in range(1, 22)]
COLS = ["unit", "cycle"] + SETTINGS + SENSORS


def load_subset(subset, data_dir):
    train = pd.read_csv(f"{data_dir}/train_{subset}.txt", sep=r"\s+", header=None, names=COLS)
    test = pd.read_csv(f"{data_dir}/test_{subset}.txt", sep=r"\s+", header=None, names=COLS)
    rul_test = pd.read_csv(f"{data_dir}/RUL_{subset}.txt", sep=r"\s+", header=None, names=["RUL"])
    return train, test, rul_test


train_df, test_df, rul_test = load_subset(SUBSET, DATA_DIR)
print("train:", train_df.shape, "| test:", test_df.shape, "| RUL_test:", rul_test.shape)
print("عدد محركات التدريب:", train_df["unit"].nunique())
print("عدد محركات الاختبار:", test_df["unit"].nunique())
print(train_df.head())

# %% 2) حساب RUL لبيانات التدريب
# في التدريب: كل محرك يشتغل حتى العطل، فـ RUL = (آخر دورة) - (الدورة الحالية)
max_cycle = train_df.groupby("unit")["cycle"].transform("max")
train_df["RUL"] = (max_cycle - train_df["cycle"]).clip(upper=RUL_CAP)

# %% 3) حذف الحساسات الثابتة (من بيانات التدريب فقط)
stds = train_df[SENSORS].std()
const_sensors = stds[stds < 1e-6].index.tolist()
# حذف الإعدادات الثابتة أيضًا لو كانت ثابتة (في FD001 و FD003 تكون شبه ثابتة)
USE_SENSORS = [s for s in SENSORS if s not in const_sensors]
print("حساسات محذوفة (ثابتة):", const_sensors)
print("حساسات مستخدمة:", len(USE_SENSORS), USE_SENSORS)

# %% 4) التطبيع (Normalization)
# FD001/FD003: ظرف تشغيل واحد -> تطبيع عام.
# FD002/FD004: 6 ظروف تشغيل -> تطبيع منفصل لكل ظرف (نجمّع الإعدادات بـ KMeans).
N_CONDITIONS = 1 if SUBSET in ("FD001", "FD003") else 6


class ConditionScaler:
    """Min-Max scaler لكل ظرف تشغيل، يتم ضبطه على التدريب فقط."""

    def __init__(self, n_conditions, features):
        self.n = n_conditions
        self.features = features
        self.kmeans = None
        self.stats = {}

    def _cond(self, df):
        if self.n == 1:
            return np.zeros(len(df), dtype=int)
        return self.kmeans.predict(df[SETTINGS].values)

    def fit(self, df):
        if self.n > 1:
            self.kmeans = KMeans(self.n, n_init=10, random_state=SEED).fit(df[SETTINGS].values)
        cond = self._cond(df)
        for c in range(self.n):
            sub = df.loc[cond == c, self.features]
            self.stats[c] = (sub.min().values, sub.max().values)
        return self

    def transform(self, df):
        df = df.copy()
        cond = self._cond(df)
        out = np.zeros((len(df), len(self.features)), dtype=np.float32)
        for c in range(self.n):
            mask = cond == c
            lo, hi = self.stats[c]
            out[mask] = (df.loc[mask, self.features].values - lo) / (hi - lo + 1e-8)
        df[self.features] = out
        return df


scaler = ConditionScaler(N_CONDITIONS, USE_SENSORS).fit(train_df)
train_scaled = scaler.transform(train_df)
test_scaled = scaler.transform(test_df)

# %% 5) النوافذ الزمنية المنزلقة
def make_train_windows(df, features, window):
    """نافذة لكل خطوة زمنية، والـ label هو RUL عند آخر خطوة في النافذة.
    المحركات الأقصر من النافذة يتم عمل padding لها بتكرار أول صف."""
    X, y, units = [], [], []
    for unit, g in df.groupby("unit"):
        arr = g[features].values.astype(np.float32)
        rul = g["RUL"].values.astype(np.float32)
        if len(arr) < window:
            pad = np.repeat(arr[:1], window - len(arr), axis=0)
            arr = np.vstack([pad, arr])
            rul = np.concatenate([np.repeat(rul[:1], window - len(rul)), rul])
        for i in range(len(arr) - window + 1):
            X.append(arr[i:i + window])
            y.append(rul[i + window - 1])
            units.append(unit)
    return np.stack(X), np.array(y, dtype=np.float32), np.array(units)


def make_test_windows(df, features, window, rul_true):
    """في الاختبار: نافذة واحدة فقط لكل محرك (آخر window خطوة)،
    والـ label الحقيقي من ملف RUL_FDxxx.txt."""
    X = []
    for unit, g in df.groupby("unit"):
        arr = g[features].values.astype(np.float32)
        if len(arr) < window:
            pad = np.repeat(arr[:1], window - len(arr), axis=0)
            arr = np.vstack([pad, arr])
        X.append(arr[-window:])
    y = np.clip(rul_true["RUL"].values, None, RUL_CAP).astype(np.float32)
    return np.stack(X), y


X_train, y_train, units_train = make_train_windows(train_scaled, USE_SENSORS, WINDOW)
X_test, y_test = make_test_windows(test_scaled, USE_SENSORS, WINDOW, rul_test)

print("X_train:", X_train.shape, "(عينات, خطوات زمنية, حساسات)")
print("y_train:", y_train.shape, "| min/max:", y_train.min(), y_train.max())
print("X_test :", X_test.shape)
print("y_test :", y_test.shape)

# %% 6) دوال التقييم (هتستخدمها في كل المراحل)
def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_pred) - np.asarray(y_true)) ** 2)))


def cmapss_score(y_true, y_pred):
    """Score الخاص بـ C-MAPSS: يعاقب التنبؤ المتأخر (d>0) أكثر من المبكر."""
    d = np.asarray(y_pred) - np.asarray(y_true)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


# اختبار سريع: نموذج "غبي" يتنبأ بمتوسط التدريب دايمًا (أي نموذج حقيقي لازم يتفوق عليه)
baseline_pred = np.full_like(y_test, y_train.mean())
print(f"Baseline (المتوسط) -> RMSE: {rmse(y_test, baseline_pred):.2f} | Score: {cmapss_score(y_test, baseline_pred):.0f}")

# %% 7) رسم للتأكد من سلامة البيانات
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

unit_id = 1
g_raw = train_df[train_df["unit"] == unit_id]
g_scl = train_scaled[train_scaled["unit"] == unit_id]
for s in USE_SENSORS[:4]:
    axes[0].plot(g_scl["cycle"], g_scl[s], label=s)
axes[0].set_title(f"حساسات مطبّعة - محرك {unit_id}")
axes[0].set_xlabel("cycle")
axes[0].legend()

axes[1].plot(g_raw["cycle"], g_raw["RUL"])
axes[1].set_title(f"RUL (بسقف {RUL_CAP}) - محرك {unit_id}")
axes[1].set_xlabel("cycle")
axes[1].set_ylabel("RUL")
plt.tight_layout()
plt.show()

# %% 8) حفظ النتائج (عشان متعيدش المعالجة كل مرة)
np.savez_compressed(
    f"{DATA_DIR}/{SUBSET}_windows_w{WINDOW}.npz",
    X_train=X_train, y_train=y_train, units_train=units_train,
    X_test=X_test, y_test=y_test,
    features=np.array(USE_SENSORS),
)
print("تم الحفظ.")

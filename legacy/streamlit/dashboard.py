# -*- coding: utf-8 -*-
"""
لوحة تحكم بسيطة (Streamlit) لعرض حالة المحركات وتنبيهات الصيانة.

التثبيت:  pip install streamlit plotly
التشغيل:  streamlit run dashboard.py
محتاج: fl_common.py + data/FD001_windows_w30.npz + models/central_gru.pt
(ولو موجود models/fedavg_gru.pt بيظهر كاختيار تاني)
"""
import json
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch

from fl_common import GRUModel, DEVICE, predict, rmse, cmapss_score

NPZ_FILE = "data/FD001_windows_w30.npz"
RESULTS_DIR = "results"
MODEL_FILES = {
    "Centralized GRU": "models/central_gru.pt",
    "FedAvg GRU": "models/fedavg_gru.pt",
}
COLORS = {"Critical": "#d62728", "Warning": "#ff9f1c", "OK": "#2ca02c"}

st.set_page_config(page_title="Engine RUL Dashboard", page_icon="✈️", layout="wide")


# ------------------------------------------------------------------ تحميل
@st.cache_data
def load_test_data():
    d = np.load(NPZ_FILE, allow_pickle=True)
    return d["X_test"], d["y_test"], [str(f) for f in d["features"]]


@st.cache_data
def get_predictions(model_path):
    X_test, _, _ = load_test_data()
    model = GRUModel(X_test.shape[2])
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.to(DEVICE)
    return predict(model, X_test)


def load_json(name):
    path = f"{RESULTS_DIR}/{name}"
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None


def status_of(rul, critical, warning):
    return "Critical" if rul <= critical else ("Warning" if rul <= warning else "OK")


# ------------------------------------------------------------------ البداية
if not os.path.exists(NPZ_FILE):
    st.error(f"ملف البيانات مش موجود: {NPZ_FILE} (شغّل phase1_cmapss_preprocessing.py الأول)")
    st.stop()

available = {k: v for k, v in MODEL_FILES.items() if os.path.exists(v)}
if not available:
    st.error("مفيش نموذج متدرّب في مجلد models (شغّل train_central.py الأول)")
    st.stop()

X_test, y_test, features = load_test_data()

# ------------------------------------------------------------------ الشريط الجانبي
st.sidebar.title("⚙️ Settings")
model_name = st.sidebar.selectbox("Model", list(available.keys()))
critical = st.sidebar.slider("Critical if RUL ≤ (cycles)", 5, 60, 30)
warning = st.sidebar.slider("Warning if RUL ≤ (cycles)", critical + 1, 120, max(60, critical + 1))
st.sidebar.caption("RUL بيتحسب بسقف 125 دورة، فأي قيمة 125 معناها 125 أو أكتر.")

pred = get_predictions(available[model_name])
df = pd.DataFrame({
    "Engine": np.arange(1, len(pred) + 1),
    "Predicted RUL": pred.round(1),
    "Actual RUL": y_test.round(1),
})
df["Error"] = (df["Predicted RUL"] - df["Actual RUL"]).round(1)
df["Status"] = [status_of(r, critical, warning) for r in df["Predicted RUL"]]

st.title("✈️ Predictive Maintenance Dashboard")
st.caption(f"Turbofan engines (C-MAPSS FD001 test set) | Model: {model_name}")

tab1, tab2, tab3 = st.tabs(["Fleet overview", "Engine details", "Model comparison"])

# ------------------------------------------------------------------ تبويب 1: نظرة عامة
with tab1:
    n_crit = int((df["Status"] == "Critical").sum())
    n_warn = int((df["Status"] == "Warning").sum())
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Engines", len(df))
    c2.metric("🔴 Critical", n_crit)
    c3.metric("🟠 Warning", n_warn)
    c4.metric("Test RMSE", f"{rmse(y_test, pred):.2f}")
    c5.metric("Test Score", f"{cmapss_score(y_test, pred):.0f}")

    if n_crit:
        crit_list = ", ".join(str(e) for e in df.loc[df["Status"] == "Critical", "Engine"])
        st.error(f"🔧 Maintenance alert: engines {crit_list} are predicted to fail within "
                 f"{critical} cycles. Schedule maintenance now.")
    else:
        st.success("No critical engines at the moment.")

    left, right = st.columns(2)
    with left:
        order = df.sort_values("Predicted RUL")
        fig = px.bar(order, x="Engine", y="Predicted RUL", color="Status",
                     color_discrete_map=COLORS, title="Predicted RUL per engine (sorted)")
        fig.update_xaxes(type="category", categoryorder="array",
                         categoryarray=order["Engine"].tolist(), showticklabels=False)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.scatter(df, x="Actual RUL", y="Predicted RUL", color="Status",
                         color_discrete_map=COLORS, hover_data=["Engine", "Error"],
                         title="Predicted vs Actual")
        fig.add_trace(go.Scatter(x=[0, 125], y=[0, 125], mode="lines",
                                 line=dict(dash="dash", color="gray"), name="Perfect"))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Engines")
    show = st.multiselect("Show status", ["Critical", "Warning", "OK"],
                          default=["Critical", "Warning", "OK"])
    table = df[df["Status"].isin(show)].sort_values("Predicted RUL")
    st.dataframe(
        table.style.apply(
            lambda col: [f"background-color: {COLORS[s]}33" for s in table["Status"]]
            if col.name == "Status" else [""] * len(col), axis=0),
        use_container_width=True, hide_index=True)

# ------------------------------------------------------------------ تبويب 2: تفاصيل محرك
with tab2:
    engine = st.selectbox("Engine", df["Engine"].tolist(),
                          index=int(df["Predicted RUL"].idxmin()))
    row = df[df["Engine"] == engine].iloc[0]
    col_a, col_b = st.columns([1, 2])

    with col_a:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=float(row["Predicted RUL"]),
            title={"text": f"Engine {engine} - Predicted RUL"},
            gauge={"axis": {"range": [0, 125]}, "bar": {"color": "#1f77b4"},
                   "steps": [{"range": [0, critical], "color": COLORS["Critical"]},
                             {"range": [critical, warning], "color": COLORS["Warning"]},
                             {"range": [warning, 125], "color": COLORS["OK"]}]}))
        gauge.update_layout(height=300, margin=dict(t=60, b=10))
        st.plotly_chart(gauge, use_container_width=True)
        st.metric("Status", row["Status"])
        st.metric("Actual RUL (test label)", f"{row['Actual RUL']:.0f}")
        st.metric("Prediction error", f"{row['Error']:+.1f} cycles")

    with col_b:
        chosen = st.multiselect("Sensors (normalized)", features, default=features[:4])
        if chosen:
            window = X_test[engine - 1]                       # آخر 30 دورة للمحرك
            sensor_df = pd.DataFrame(window, columns=features)[chosen]
            sensor_df.index = np.arange(-len(window) + 1, 1)   # 0 = آخر دورة مسجّلة
            fig = px.line(sensor_df, labels={"index": "cycle (0 = latest)", "value": "normalized value"},
                          title=f"Engine {engine}: last {len(window)} cycles")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("اختار حساس واحد على الأقل.")

# ------------------------------------------------------------------ تبويب 3: مقارنة النماذج
with tab3:
    rows = []
    central, local, fedavg = load_json("central.json"), load_json("local.json"), load_json("fedavg.json")
    if central:
        rows.append({"Method": "Centralized", "Test RMSE": central["test_rmse"], "Test Score": central["test_score"]})
    if local:
        rows.append({"Method": "Local only (mean of clients)", "Test RMSE": local["mean_test_rmse"],
                     "Test Score": local["mean_test_score"]})
    if fedavg:
        rows.append({"Method": "FedAvg", "Test RMSE": fedavg["test_rmse"], "Test Score": fedavg["test_score"]})

    if rows:
        comp = pd.DataFrame(rows)
        st.dataframe(comp.round(2), use_container_width=True, hide_index=True)
        fig = px.bar(comp, x="Method", y="Test RMSE", text_auto=".2f", title="Test RMSE (lower is better)")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("لسه مفيش نتايج محفوظة في مجلد results.")

    if local:
        st.subheader("Local training per client")
        st.dataframe(pd.DataFrame(local["clients"]).round(2), use_container_width=True, hide_index=True)

    if fedavg:
        hist = pd.DataFrame(fedavg["history"])
        fig = px.line(hist, x="round", y="test_rmse", title="FedAvg test RMSE across rounds")
        if central:
            fig.add_hline(y=central["test_rmse"], line_dash="dash", line_color="green",
                          annotation_text="Centralized")
        st.plotly_chart(fig, use_container_width=True)

    prox = load_json("fedprox_experiments.json")
    if prox:
        st.subheader("FedAvg vs FedProx (mean of last 5 rounds)")
        pdf = pd.DataFrame(prox.values())
        pdf["Method"] = pdf["mu"].apply(lambda m: "FedAvg" if m == 0 else f"FedProx (mu={m})")
        pivot = pdf.pivot_table(index="alpha", columns="Method", values="last5_rmse", aggfunc="mean")
        st.dataframe(pivot.round(2), use_container_width=True)

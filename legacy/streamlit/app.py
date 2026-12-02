# -*- coding: utf-8 -*-
"""
EngineGuard AI
Federated predictive maintenance for aircraft engines (NASA C-MAPSS).

Run:   streamlit run app.py
Needs: pip install streamlit plotly pandas numpy   (+ torch for live predictions)
Files: app.py, fl_common.py, data/FD001_windows_w30.npz, models/*.pt, results/*
"""
from __future__ import annotations

import inspect
import json
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# =====================================================================================
# CONFIG  (عدّل البيانات دي)
# =====================================================================================
APP_NAME = "EngineGuard AI"
TEAM = {
    "university": {"en": "Your University", "ar": "اسم الجامعة"},
    "department": {"en": "Aerospace / Computer Engineering Department", "ar": "قسم هندسة الطيران / الحاسبات والمعلومات"},
    "supervisor": {"en": "Supervisor name", "ar": "اسم المشرف"},
    "members": ["Student name 1", "Student name 2", "Student name 3"],
    "year": "2026",
}

TEST_FILES = ["data/FD001_test_only.npz", "data/FD001_windows_w30.npz"]   # ملف الاختبار الخفيف (للنشر) ثم الكامل
PRED_FILE = "data/predictions.npz"                                        # تنبؤات محسوبة مسبقاً (للنشر بدون PyTorch)
QUICK_MODEL = "models/quick_model.joblib"
QUICK_GRID = "models/quick_grid.npz"                                      # نسخة خفيفة من المقدّر السريع (للنشر)
RESULTS_DIR = "results"
MODEL_FILES = {"central": "models/central_gru.pt", "fedavg": "models/fedavg_gru.pt"}

COLORS = {"critical": "#E5484D", "warning": "#F5A524", "ok": "#30A46C"}
EMOJI = {"critical": "🔴", "warning": "🟠", "ok": "🟢"}
PALETTE = ["#0E7C86", "#E5484D", "#F5A524", "#6E56CF", "#30A46C", "#3E63DD"]
DEFENSE_ORDER = ["fedavg", "median", "trimmed_mean", "krum", "multikrum"]

# =====================================================================================
# TRANSLATIONS  (English, Arabic)
# =====================================================================================
TR = {
    # navigation
    "nav_overview": ("Overview", "نظرة عامة"),
    "nav_fleet": ("Fleet Monitor", "مراقبة الأسطول"),
    "nav_engine": ("Engine Details", "تفاصيل المحرك"),
    "nav_lab": ("Federated Learning Lab", "مختبر التعلم الاتحادي"),
    "nav_security": ("Security", "الأمان"),
    "nav_privacy": ("Privacy & Efficiency", "الخصوصية والكفاءة"),
    "nav_about": ("About", "عن المشروع"),
    # sidebar
    "language": ("Language / اللغة", "Language / اللغة"),
    "model": ("Prediction model", "نموذج التنبؤ"),
    "model_central": ("Centralized GRU", "GRU مركزي"),
    "model_fedavg": ("Federated GRU (FedAvg)", "GRU اتحادي (FedAvg)"),
    "thresholds": ("Alert thresholds", "حدود التنبيه"),
    "crit_label": ("Critical if RUL ≤ (cycles)", "حرج إذا كان RUL ≤ (دورة)"),
    "warn_label": ("Warning if RUL ≤ (cycles)", "تحذير إذا كان RUL ≤ (دورة)"),
    "rul_cap_note": ("RUL is capped at 125 cycles, so 125 means “125 or more”.",
                     "الـ RUL محدد بسقف 125 دورة، فالقيمة 125 تعني «125 أو أكثر»."),
    # common
    "engines": ("Engines", "المحركات"),
    "critical": ("Critical", "حرج"),
    "warning": ("Warning", "تحذير"),
    "ok": ("Healthy", "سليم"),
    "status": ("Status", "الحالة"),
    "engine": ("Engine", "المحرك"),
    "predicted_rul": ("Predicted RUL", "RUL المتوقع"),
    "actual_rul": ("Actual RUL", "RUL الحقيقي"),
    "error": ("Error", "الخطأ"),
    "action": ("Recommended action", "الإجراء الموصى به"),
    "cycles": ("cycles", "دورة"),
    "rmse": ("Test RMSE", "RMSE على الاختبار"),
    "score": ("Test Score", "Score على الاختبار"),
    "lower_better": ("Lower is better", "الأقل هو الأفضل"),
    "not_run_yet": ("No results yet. Run the matching experiment script to populate this section.",
                    "لا توجد نتائج بعد. شغّل سكريبت التجربة المقابلة لتظهر هنا."),
    "download_report": ("Download maintenance report (CSV)", "تحميل تقرير الصيانة (CSV)"),
    "no_models": ("No trained model found in the models folder. Run train_central.py first.",
                  "لا يوجد نموذج مدرّب في مجلد models. شغّل train_central.py أولاً."),
    "no_data": ("Test data file not found. Run phase1_cmapss_preprocessing.py first.",
                "ملف بيانات الاختبار غير موجود. شغّل phase1_cmapss_preprocessing.py أولاً."),
    "no_torch": ("Could not run the model for live predictions: {err}",
                 "تعذّر تشغيل النموذج للتنبؤ المباشر: {err}"),
    "act_critical": ("Schedule maintenance immediately", "جدولة الصيانة فوراً"),
    "act_warning": ("Plan maintenance in the next service window", "التخطيط للصيانة في أقرب نافذة خدمة"),
    "act_ok": ("Routine monitoring", "مراقبة دورية"),
    # overview
    "tagline": ("Privacy-preserving predictive maintenance: airlines train one shared engine-health model without sharing raw sensor data.",
                "صيانة تنبؤية تحافظ على الخصوصية: شركات الطيران تدرّب نموذجاً مشتركاً لصحة المحركات دون مشاركة بيانات الحساسات الخام."),
    "chip_fl": ("Federated Learning", "التعلم الاتحادي"),
    "chip_pdm": ("Predictive Maintenance", "الصيانة التنبؤية"),
    "chip_priv": ("Differential Privacy", "الخصوصية التفاضلية"),
    "chip_sec": ("Robust Aggregation", "تجميع مقاوم للهجمات"),
    "chip_data": ("NASA C-MAPSS", "NASA C-MAPSS"),
    "kpi_mean_rul": ("Mean predicted RUL", "متوسط RUL المتوقع"),
    "how_title": ("How it works", "كيف يعمل النظام"),
    "step1_t": ("Local training", "تدريب محلي"),
    "step1_d": ("Each airline trains on its own sensor data.", "كل شركة تدرّب على بيانات حساساتها."),
    "step2_t": ("Share weights only", "مشاركة الأوزان فقط"),
    "step2_d": ("Raw data never leaves the airline.", "البيانات الخام لا تغادر الشركة."),
    "step3_t": ("Secure aggregation", "تجميع آمن"),
    "step3_d": ("The server combines updates (FedAvg, Median, ...).", "السيرفر يجمع التحديثات (FedAvg وMedian وغيرها)."),
    "step4_t": ("Better shared model", "نموذج مشترك أفضل"),
    "step4_d": ("The improved model returns to every airline.", "يعود النموذج المحسّن لكل شركة."),
    "alerts_title": ("Top maintenance alerts", "أهم تنبيهات الصيانة"),
    "no_alerts": ("No engine is below the critical threshold.", "لا يوجد محرك تحت الحد الحرج."),
    "key_results": ("Key results", "أهم النتائج"),
    "key_results_caption": ("Test RMSE in cycles on the C-MAPSS FD001 test set. Lower is better.",
                            "RMSE بالدورات على بيانات اختبار C-MAPSS FD001. الأقل هو الأفضل."),
    "centralized": ("Centralized", "مركزي"),
    "local_only": ("Local only (mean)", "محلي فقط (المتوسط)"),
    "federated": ("Federated (FedAvg)", "اتحادي (FedAvg)"),
    # fleet
    "fleet_title": ("Fleet Monitor", "مراقبة الأسطول"),
    "fleet_sub": ("Predicted remaining useful life for every engine, with maintenance priorities.",
                  "العمر المتبقي المتوقع لكل محرك مع أولويات الصيانة."),
    "filter_status": ("Show status", "عرض الحالة"),
    "status_dist": ("Fleet status", "حالة الأسطول"),
    "rul_by_engine": ("Predicted RUL per engine (sorted)", "RUL المتوقع لكل محرك (مرتب)"),
    "engines_table": ("Engines", "المحركات"),
    "pred_vs_actual": ("Predicted vs actual RUL", "RUL المتوقع مقابل الحقيقي"),
    "perfect": ("Perfect prediction", "تنبؤ مثالي"),
    # engine
    "engine_title": ("Engine Details", "تفاصيل المحرك"),
    "engine_sub": ("Inspect one engine: predicted health, recommended action and recent sensor behavior.",
                   "افحص محركاً واحداً: الصحة المتوقعة والإجراء الموصى به وسلوك الحساسات الأخير."),
    "select_engine": ("Select engine", "اختر المحرك"),
    "gauge_title": ("Predicted remaining useful life", "العمر المتبقي المتوقع"),
    "sensors": ("Sensors (normalized)", "الحساسات (مطبّعة)"),
    "compare_fleet": ("Compare with fleet average", "مقارنة بمتوسط الأسطول"),
    "last_cycles": ("Last {n} recorded cycles", "آخر {n} دورة مسجّلة"),
    "cycle_axis": ("cycle (0 = latest)", "الدورة (0 = الأحدث)"),
    "value_axis": ("normalized value", "القيمة المطبّعة"),
    "pick_sensor": ("Pick at least one sensor.", "اختر حساساً واحداً على الأقل."),
    "test_label_note": ("Actual RUL comes from the test labels and would be unknown in real operation.",
                        "الـ RUL الحقيقي من بيانات الاختبار، وسيكون مجهولاً في التشغيل الفعلي."),
    "fleet_avg": ("fleet avg", "متوسط الأسطول"),
    # lab
    "lab_title": ("Federated Learning Lab", "مختبر التعلم الاتحادي"),
    "lab_sub": ("How the federated model compares with centralized and local-only training.",
                "مقارنة النموذج الاتحادي بالتدريب المركزي والمحلي."),
    "tab_cmp": ("Centralized vs Local vs Federated", "مركزي مقابل محلي مقابل اتحادي"),
    "tab_prox": ("FedAvg vs FedProx", "FedAvg مقابل FedProx"),
    "convergence": ("Federated model across rounds", "النموذج الاتحادي عبر الجولات"),
    "round": ("Round", "الجولة"),
    "per_client": ("Each client alone vs the shared model", "كل عميل منفرداً مقابل النموذج المشترك"),
    "client": ("Client", "العميل"),
    "client_engines": ("Engines", "المحركات"),
    "local_rmse": ("Local RMSE", "RMSE المحلي"),
    "fed_rmse": ("Federated RMSE", "RMSE الاتحادي"),
    "improvement": ("Improvement", "التحسّن"),
    "lab_note_clients": ("Clients with little data gain the most from collaboration.",
                         "العملاء أصحاب البيانات القليلة هم الأكثر استفادة من التعاون."),
    "alpha_lbl": ("Heterogeneity (alpha, lower = more different clients)", "درجة الاختلاف (alpha، الأقل = اختلاف أكبر)"),
    "method": ("Method", "الطريقة"),
    "prox_note": ("Mean test RMSE over the last 5 rounds. FedProx added no benefit in this setup.",
                  "متوسط RMSE على الاختبار في آخر 5 جولات. FedProx لم يضف فائدة في هذا الإعداد."),
    # security
    "sec_title": ("Security: attacks and defenses", "الأمان: الهجمات والدفاعات"),
    "sec_sub": ("What happens when some airlines are malicious, and how robust aggregation protects the shared model.",
                "ماذا يحدث عند وجود شركات خبيثة، وكيف يحمي التجميع المقاوم النموذج المشترك."),
    "attack": ("Attack", "الهجوم"),
    "attack_label_poison": ("Label poisoning", "تسميم التسميات"),
    "attack_sign_flip": ("Sign flipping", "عكس الإشارة"),
    "metric": ("Metric", "المقياس"),
    "metric_rmse": ("RMSE", "RMSE"),
    "metric_score": ("Score", "Score"),
    "log_scale": ("Log scale", "مقياس لوغاريتمي"),
    "malicious_pct": ("% malicious clients", "نسبة العملاء الخبيثين %"),
    "defense": ("Defense", "الدفاع"),
    "def_fedavg": ("FedAvg (no defense)", "FedAvg (بدون دفاع)"),
    "def_median": ("Median", "Median"),
    "def_trimmed_mean": ("Trimmed Mean", "Trimmed Mean"),
    "def_krum": ("Krum", "Krum"),
    "def_multikrum": ("Multi-Krum", "Multi-Krum"),
    "sec_kpi": ("At {pct}% malicious clients", "عند {pct}% عملاء خبيثين"),
    "sec_kpi_fedavg": ("Without defense", "بدون دفاع"),
    "sec_kpi_best": ("Best defense: {name}", "أفضل دفاع: {name}"),
    "heatmap_title": ("RMSE by defense and attack strength", "RMSE حسب الدفاع وقوة الهجوم"),
    "threats_title": ("About the attacks", "عن الهجمات"),
    "attack_label_poison_d": (
        "A malicious airline trains on reversed RUL labels, teaching the model that failing engines look healthy.",
        "شركة خبيثة تدرّب على قيم RUL معكوسة، فيتعلّم النموذج أن المحركات المعطوبة تبدو سليمة."),
    "attack_sign_flip_d": (
        "A malicious airline reverses and amplifies its model update to drag the shared model in the wrong direction.",
        "شركة خبيثة تعكس تحديثها وتضخّمه لسحب النموذج المشترك في الاتجاه الخاطئ."),
    "defenses_title": ("About the defenses", "عن الدفاعات"),
    "def_median_d": ("Takes the per-parameter median of all updates, so a few extreme updates cannot dominate.",
                     "يأخذ وسيط كل بارامتر عبر كل التحديثات، فلا تسيطر عليه تحديثات قليلة متطرفة."),
    "def_trimmed_mean_d": ("Drops the highest and lowest values per parameter, then averages the rest.",
                           "يحذف أعلى وأقل القيم لكل بارامتر ثم يتوسط الباقي."),
    "def_krum_d": ("Keeps only the update closest to the others. Robust, but wastes information when no attack happens.",
                   "يحتفظ فقط بالتحديث الأقرب لباقي التحديثات. مقاوم لكنه يضيّع معلومات عند غياب الهجوم."),
    "sec_note": ("Single seed per cell: differences below about 0.5 RMSE are noise.",
                 "seed واحد لكل خلية: الفروق الأقل من حوالي 0.5 RMSE تُعد ضوضاء."),
    # privacy & efficiency
    "priv_title": ("Privacy & Efficiency", "الخصوصية والكفاءة"),
    "priv_sub": ("The cost of protecting data, saving bandwidth, and the value of more participants.",
                 "تكلفة حماية البيانات، وتوفير النطاق الترددي، وقيمة زيادة المشاركين."),
    "tab_dp": ("Differential privacy", "الخصوصية التفاضلية"),
    "tab_comm": ("Communication cost", "تكلفة الاتصال"),
    "tab_scale": ("Number of clients", "عدد العملاء"),
    "epsilon": ("ε (privacy budget, smaller = stronger privacy)", "ε (ميزانية الخصوصية، الأصغر = خصوصية أقوى)"),
    "dp_setting": ("Setting", "الإعداد"),
    "dp_noise": ("Noise multiplier", "مضاعف الضوضاء"),
    "dp_no_dp": ("No DP", "بدون خصوصية"),
    "dp_clip": ("Clip only", "قص فقط"),
    "dp_caption": ("ε is computed per training sample (window) at δ = 1e-5. Windows from one engine overlap, so engine-level protection is weaker than the stated ε.",
                   "تم حساب ε لكل عينة تدريب (نافذة) عند δ = 1e-5. نوافذ المحرك الواحد متداخلة، فحماية المحرك ككل أضعف من ε المذكورة."),
    "upload_mb": ("Total upload (MB)", "إجمالي الرفع (MB)"),
    "compression_x": ("Compression", "نسبة الضغط"),
    "comm_caption": ("Total client-to-server traffic over all rounds. Quantization keeps accuracy while shrinking updates.",
                     "إجمالي حركة البيانات من العملاء للسيرفر عبر كل الجولات. الـ Quantization يحافظ على الدقة مع تصغير التحديثات."),
    "n_clients": ("Number of participating clients", "عدد العملاء المشاركين"),
    "scale_caption": ("Each client holds 10 engines; 1 client means local-only training. Mean ± std over seeds.",
                      "كل عميل يملك 10 محركات؛ عميل واحد يعني تدريباً محلياً فقط. المتوسط ± الانحراف عبر الـ seeds."),
    # quick estimator
    "nav_quick": ("Quick Estimator", "المقدّر السريع"),
    "quick_title": ("Quick Maintenance Estimator", "مقدّر الصيانة السريع"),
    "quick_sub": ("Enter flights, operating hours and turbine temperature to estimate how much life an engine has left.",
                  "أدخل عدد الرحلات وساعات التشغيل ودرجة الحرارة لتقدير العمر المتبقي للمحرك."),
    "quick_missing": ("Quick model not found. Run train_quick_model.py first.",
                      "النموذج السريع غير موجود. شغّل train_quick_model.py أولاً."),
    "in_flights": ("Flights since last overhaul", "عدد الرحلات منذ آخر Overhaul"),
    "in_hours": ("Operating hours since last overhaul", "ساعات التشغيل منذ آخر Overhaul"),
    "in_temp": ("Turbine outlet temperature (T50)", "درجة حرارة مخرج التوربين (T50)"),
    "temp_unit": ("Temperature unit", "وحدة الحرارة"),
    "rem_flights": ("Remaining flights", "الرحلات المتبقية"),
    "rem_hours": ("Remaining operating hours", "ساعات التشغيل المتبقية"),
    "hpf": ("Avg hours per flight", "متوسط ساعات الرحلة"),
    "hours_unit": ("hours / flight", "ساعة / رحلة"),
    "likely_range": ("likely range", "المدى المرجّح"),
    "plan_before": ("Conservative plan: schedule maintenance before about {f} flights (≈ {h} hours), the lower end of the range.",
                    "خطة متحفظة: جدولة الصيانة قبل حوالي {f} رحلة (≈ {h} ساعة)، أي الطرف الأدنى من المدى."),
    "issue_flights": ("Flights exceed the range the model has seen (max {v}).",
                      "عدد الرحلات يتجاوز المدى الذي رآه النموذج (الحد الأقصى {v})."),
    "issue_temp": ("Temperature is outside the calibrated range ({lo} to {hi} °C).",
                   "الحرارة خارج المدى المعايَر ({lo} إلى {hi} °م)."),
    "unreliable": ("The estimate is unreliable for these inputs.", "التقدير غير موثوق لهذه المدخلات."),
    "whatif": ("What-if analysis", "تحليل «ماذا لو»"),
    "vs_temp": ("Remaining flights vs temperature (at your flights)", "الرحلات المتبقية مقابل الحرارة (عند عدد رحلاتك)"),
    "vs_flights": ("Remaining flights vs flights flown (at your temperature)", "الرحلات المتبقية مقابل الرحلات المنفذة (عند حرارتك)"),
    "temp_axis": ("Temperature (°C)", "الحرارة (°م)"),
    "flights_axis": ("Flights flown", "الرحلات المنفذة"),
    "rem_axis": ("Remaining flights", "الرحلات المتبقية"),
    "map_title": ("Where this engine sits among the training engines", "موقع هذا المحرك بين محركات التدريب"),
    "your_engine": ("Your engine", "محركك"),
    "band": ("10%–90% range", "مدى 10%–90%"),
    "median": ("Estimate", "التقدير"),
    "quick_acc_title": ("How accurate is it?", "ما مدى دقته؟"),
    "qm_mean": ("Mean baseline", "خط الأساس (المتوسط)"),
    "qm_flights": ("Flights only", "الرحلات فقط"),
    "qm_both": ("Flights + temperature", "الرحلات + الحرارة"),
    "qm_gru": ("Full-sensor GRU (centralized)", "GRU بكل الحساسات (مركزي)"),
    "quick_acc_note": (
        "This estimator sees only two numbers, so it is much less accurate than the full-sensor GRU. Use it for quick screening, not final decisions.",
        "هذا المقدّر يرى رقمين فقط، لذا هو أقل دقة بكثير من GRU بكل الحساسات. استخدمه للفحص السريع وليس للقرار النهائي."),
    "quick_limits": (
        "Calibrated on the simulated C-MAPSS engine (T50 = low-pressure turbine outlet temperature, the closest sensor to EGT). "
        "The dataset has no operating hours, so hours are only used to convert remaining flights into remaining hours. "
        "For a real fleet, retrain on its own data. This is not a certified airworthiness decision.",
        "معايَر على محرك C-MAPSS المحاكى (T50 = حرارة مخرج التوربين منخفض الضغط، أقرب حساس لـ EGT). "
        "البيانات لا تحتوي ساعات تشغيل، فتُستخدم الساعات فقط لتحويل الرحلات المتبقية إلى ساعات متبقية. "
        "لأسطول حقيقي، أعد التدريب على بياناته. هذا ليس قراراً معتمداً لصلاحية الطيران."),
    "col_model": ("Model", "النموذج"),
    # about
    "about_title": ("About EngineGuard AI", "عن EngineGuard AI"),
    "about_problem_t": ("The problem", "المشكلة"),
    "about_problem": (
        "Predictive maintenance needs large and diverse data, but dangerous failures are rare inside a single fleet, "
        "and sensor data is commercially sensitive and legally restricted. Each airline alone ends up with a weak model.",
        "الصيانة التنبؤية تحتاج بيانات ضخمة ومتنوعة، لكن الأعطال الخطيرة نادرة داخل أسطول واحد، "
        "وبيانات الحساسات حساسة تجارياً وقانونياً. والنتيجة نموذج ضعيف لكل شركة منفردة."),
    "about_solution_t": ("The solution", "الحل"),
    "about_solution": (
        "EngineGuard AI trains one shared remaining-useful-life (RUL) model with federated learning: "
        "only model updates leave each airline, never the raw sensor data. The system is hardened against malicious "
        "participants, supports differential privacy, and compresses communication.",
        "يدرّب EngineGuard AI نموذجاً مشتركاً للعمر المتبقي (RUL) بالتعلم الاتحادي: "
        "تغادر الشركة تحديثات النموذج فقط، وليس بيانات الحساسات الخام. والنظام محصّن ضد المشاركين الخبثاء، "
        "ويدعم الخصوصية التفاضلية، ويضغط الاتصال."),
    "about_method_t": ("Method", "المنهجية"),
    "about_method": (
        "- **Data:** NASA C-MAPSS turbofan degradation (FD001), sliding windows of 30 cycles, RUL capped at 125.\n"
        "- **Model:** 2-layer GRU, trained centrally, locally and federated (FedAvg, FedProx).\n"
        "- **Clients:** simulated airlines with non-IID data (Dirichlet split).\n"
        "- **Security:** label poisoning and sign flipping vs Median, Trimmed Mean, Krum.\n"
        "- **Privacy:** DP-SGD with Opacus, privacy budget tracked with an RDP accountant.\n"
        "- **Efficiency:** 8/4-bit quantization and top-k sparsification with error feedback.",
        "- **البيانات:** تدهور محركات NASA C-MAPSS (FD001)، نوافذ زمنية بطول 30 دورة، وسقف RUL = 125.\n"
        "- **النموذج:** GRU من طبقتين، يُدرَّب مركزياً ومحلياً واتحادياً (FedAvg وFedProx).\n"
        "- **العملاء:** شركات طيران محاكاة ببيانات غير متجانسة (تقسيم Dirichlet).\n"
        "- **الأمان:** تسميم التسميات وعكس الإشارة مقابل Median وTrimmed Mean وKrum.\n"
        "- **الخصوصية:** DP-SGD بمكتبة Opacus مع حساب ميزانية الخصوصية بـ RDP.\n"
        "- **الكفاءة:** Quantization بـ 8 و4 بت وTop-k مع Error Feedback."),
    "about_limits_t": ("Limitations and honest notes", "القيود وملاحظات أمينة"),
    "about_limits": (
        "- C-MAPSS is simulated data; real fleets may behave differently.\n"
        "- Federated learning is simulated on one machine (clients trained one after another).\n"
        "- Most experiments use a single seed: differences below roughly 1 RMSE should not be over-interpreted.\n"
        "- Privacy budgets are per training window, not per engine.\n"
        "- Attacks are simulated programmatically.",
        "- بيانات C-MAPSS محاكاة، والأساطيل الحقيقية قد تتصرف بشكل مختلف.\n"
        "- التعلم الاتحادي مُحاكى على جهاز واحد (العملاء يُدرَّبون واحداً تلو الآخر).\n"
        "- معظم التجارب بـ seed واحد، فلا يُبالغ في تفسير فروق أقل من حوالي 1 RMSE.\n"
        "- ميزانيات الخصوصية لكل نافذة تدريب وليست لكل محرك.\n"
        "- الهجمات محاكاة برمجياً."),
    "about_data_t": ("Dataset & references", "البيانات والمراجع"),
    "about_refs": (
        "- A. Saxena and K. Goebel (2008), “Turbofan Engine Degradation Simulation Data Set”, NASA Ames Prognostics Data Repository.\n"
        "- McMahan et al., Communication-Efficient Learning of Deep Networks from Decentralized Data (FedAvg).\n"
        "- Li et al., Federated Optimization in Heterogeneous Networks (FedProx).\n"
        "- Opacus: differential privacy for PyTorch.",
        "- A. Saxena and K. Goebel (2008), “Turbofan Engine Degradation Simulation Data Set”, NASA Ames Prognostics Data Repository.\n"
        "- McMahan et al., Communication-Efficient Learning of Deep Networks from Decentralized Data (FedAvg).\n"
        "- Li et al., Federated Optimization in Heterogeneous Networks (FedProx).\n"
        "- Opacus: differential privacy for PyTorch."),
    "about_stack_t": ("Tech stack", "التقنيات المستخدمة"),
    "about_team_t": ("Team", "الفريق"),
    "supervisor": ("Supervisor", "المشرف"),
    "graduation_project": ("Graduation project", "مشروع تخرج"),
}


# =====================================================================================
# HELPERS
# =====================================================================================
def lang() -> str:
    return st.session_state.get("lang", "en")


def t(key: str, **fmt) -> str:
    pair = TR.get(key)
    text = pair[1 if lang() == "ar" else 0] if pair else key
    return text.format(**fmt) if fmt else text


def thresholds() -> tuple[int, int]:
    crit = int(st.session_state.get("crit", 30))
    warn = int(st.session_state.get("warn", 60))
    return crit, max(warn, crit + 1)


def stretch(fn) -> dict:
    """يختار وسيط العرض الصحيح حسب إصدار Streamlit (use_container_width أو width='stretch')."""
    p = inspect.signature(fn).parameters
    w = p.get("width")
    if w is not None and w.default == "stretch":
        return {}
    if w is not None and w.default == "content":
        return {"width": "stretch"}
    if "use_container_width" in p:
        return {"use_container_width": True}
    return {}


def show(fig):
    st.plotly_chart(style_fig(fig), **stretch(st.plotly_chart))


def style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Cairo, Inter, sans-serif"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        colorway=PALETTE,
    )
    fig.update_xaxes(gridcolor="rgba(128,128,128,.18)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,.18)", zeroline=False)
    return fig


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_pred) - np.asarray(y_true)) ** 2)))


def cmapss_score(y_true, y_pred) -> float:
    d = np.asarray(y_pred) - np.asarray(y_true)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def mtime(path: str) -> float:
    return os.path.getmtime(path) if os.path.exists(path) else 0.0


# ------------------------------------------------------------------ data layer
@st.cache_data(show_spinner=False)
def _load_test(path: str, stamp: float):
    d = np.load(path, allow_pickle=True)
    return d["X_test"], d["y_test"], [str(f) for f in d["features"]]


@st.cache_data(show_spinner=False)
def _predict(model_path: str, stamp: float, npz_path: str, npz_stamp: float):
    import torch
    from fl_common import GRUModel, DEVICE, predict
    X, _, _ = _load_test(npz_path, npz_stamp)
    model = GRUModel(X.shape[2])
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.to(DEVICE)
    return predict(model, X)


@st.cache_data(show_spinner=False)
def _read_json(path: str, stamp: float):
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None


@st.cache_data(show_spinner=False)
def _read_csv(path: str, stamp: float):
    return pd.read_csv(path) if os.path.exists(path) else None


def read_json(name: str):
    p = f"{RESULTS_DIR}/{name}"
    return _read_json(p, mtime(p))


def read_csv(name: str):
    p = f"{RESULTS_DIR}/{name}"
    return _read_csv(p, mtime(p))


def test_file():
    for path in TEST_FILES:
        if os.path.exists(path):
            return path
    return None


@st.cache_data(show_spinner=False)
def _precomputed(path: str, stamp: float, key: str):
    if not os.path.exists(path):
        return None
    d = np.load(path)
    return d[key] if key in d.files else None


def available_models() -> dict:
    """نموذج متاح لو ملف الأوزان موجود، أو لو فيه تنبؤات محسوبة مسبقاً له."""
    pre = set(np.load(PRED_FILE).files) if os.path.exists(PRED_FILE) else set()
    return {k: v for k, v in MODEL_FILES.items() if os.path.exists(v) or k in pre}


def require_fleet():
    """بيرجّع (df, X_test, features, y, pred) أو يوقف الصفحة برسالة واضحة."""
    tf = test_file()
    if tf is None:
        st.error(t("no_data"))
        st.stop()
    models = available_models()
    if not models:
        st.error(t("no_models"))
        st.stop()
    key = st.session_state.get("model_name")
    if key not in models:
        key = next(iter(models))
    X, y, feats = _load_test(tf, mtime(tf))
    pred, last_err = None, "no predictions found"
    if os.path.exists(models[key]):                      # محلياً: تشغيل النموذج الفعلي
        try:
            pred = _predict(models[key], mtime(models[key]), tf, mtime(tf))
        except Exception as err:                          # PyTorch غير متثبت أو ملف تالف
            last_err = str(err)
    if pred is None:                                      # على الاستضافة: التنبؤات المحسوبة مسبقاً
        pred = _precomputed(PRED_FILE, mtime(PRED_FILE), key)
    if pred is None or len(pred) != len(y):
        st.error(t("no_torch", err=last_err))
        st.stop()
    crit, warn = thresholds()
    status = np.where(pred <= crit, "critical", np.where(pred <= warn, "warning", "ok"))
    df = pd.DataFrame({"engine": np.arange(1, len(pred) + 1), "pred": np.round(pred, 1),
                       "actual": np.round(y, 1), "status": status})
    df["error"] = (df["pred"] - df["actual"]).round(1)
    return df, X, feats, y, pred


# ------------------------------------------------------------------ html pieces
def hero(title: str, subtitle: str, chips: list[str] | None = None):
    chips_html = "".join(f"<span class='eg-chip'>{c}</span>" for c in (chips or []))
    st.markdown(f"<div class='eg-hero'><div class='eg-hero-title'>🛡️ {title}</div>"
                f"<div class='eg-hero-sub'>{subtitle}</div><div class='eg-chips'>{chips_html}</div></div>",
                unsafe_allow_html=True)


def page_header(title: str, subtitle: str):
    st.markdown(f"<div class='eg-header'><h1>{title}</h1><p>{subtitle}</p></div>", unsafe_allow_html=True)


def kpi(label: str, value: str, color: str = "#0E7C86", sub: str = "") -> str:
    sub_html = f"<div class='eg-kpi-sub'>{sub}</div>" if sub else ""
    return (f"<div class='eg-kpi' style='border-top:4px solid {color}'>"
            f"<div class='eg-kpi-label'>{label}</div><div class='eg-kpi-value'>{value}</div>{sub_html}</div>")


def kpi_row(items: list[tuple]):
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        col.markdown(kpi(*item), unsafe_allow_html=True)


def badge(status: str) -> str:
    c = COLORS[status]
    return f"<span class='eg-badge' style='background:{c}22;color:{c};border:1px solid {c}66'>{EMOJI[status]} {t(status)}</span>"


def inject_css():
    ar = lang() == "ar"
    css = """
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700&family=Inter:wght@400;600;700&display=swap');
html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea, select {
    font-family: 'Cairo', 'Inter', system-ui, sans-serif !important; }
.block-container { padding-top: 2.2rem; max-width: 1250px; }
[data-testid="stAppDeployButton"], .stDeployButton, #MainMenu, footer { display: none !important; }
.eg-hero { background: linear-gradient(135deg, #0B1F3A 0%, #0E4D64 55%, #0E7C86 100%); color: #fff;
    border-radius: 18px; padding: 34px 38px; margin-bottom: 22px; box-shadow: 0 8px 28px rgba(14,124,134,.25); }
.eg-hero-title { font-size: 2.3rem; font-weight: 700; letter-spacing: .3px; }
.eg-hero-sub { font-size: 1.08rem; opacity: .92; margin-top: 8px; max-width: 880px; line-height: 1.7; }
.eg-chips { margin-top: 18px; display: flex; flex-wrap: wrap; gap: 8px; }
.eg-chip { background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.28); padding: 4px 14px;
    border-radius: 999px; font-size: .86rem; }
.eg-header h1 { font-size: 1.9rem; margin: 0 0 4px 0; padding: 0; }
.eg-header p { opacity: .72; margin: 0 0 18px 0; }
.eg-kpi { background: rgba(128,128,128,.07); border: 1px solid rgba(128,128,128,.22); border-radius: 14px;
    padding: 14px 18px; margin-bottom: 10px; }
.eg-kpi-label { font-size: .85rem; opacity: .72; }
.eg-kpi-value { font-size: 1.85rem; font-weight: 700; line-height: 1.25; }
.eg-kpi-sub { font-size: .78rem; opacity: .6; }
.eg-badge { display: inline-block; padding: 2px 12px; border-radius: 999px; font-size: .82rem; font-weight: 600; }
.eg-flow { display: flex; align-items: stretch; gap: 8px; flex-wrap: wrap; }
.eg-step { flex: 1; min-width: 150px; background: rgba(128,128,128,.07); border: 1px solid rgba(128,128,128,.22);
    border-radius: 14px; padding: 14px 16px; }
.eg-step-n { display:inline-block; width: 26px; height: 26px; line-height: 26px; text-align: center; border-radius: 50%;
    background: #0E7C86; color: #fff; font-weight: 700; font-size: .85rem; margin-bottom: 6px; }
.eg-step-t { font-weight: 700; }
.eg-step-d { font-size: .86rem; opacity: .75; margin-top: 2px; }
.eg-arrow { align-self: center; font-size: 1.3rem; opacity: .5; }
.eg-alert { display: flex; justify-content: space-between; align-items: center; padding: 10px 14px; margin-bottom: 8px;
    border-radius: 12px; background: rgba(128,128,128,.07); border: 1px solid rgba(128,128,128,.22); }
.eg-footer { text-align: center; opacity: .5; font-size: .8rem; margin-top: 30px; }
"""
    if ar:
        css += """
.stApp, section[data-testid="stSidebar"], .stMarkdown, .stTabs, [data-testid="stWidgetLabel"],
[data-testid="stAlert"], .eg-hero, .eg-header, .eg-kpi, .eg-step, .eg-alert { direction: rtl; text-align: right; }
.stPlotlyChart, .js-plotly-plot, [data-testid="stDataFrame"] { direction: ltr; text-align: left; }
.eg-arrow { transform: scaleX(-1); }
"""
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def footer():
    st.markdown(f"<div class='eg-footer'>{APP_NAME} · {TEAM['year']}</div>", unsafe_allow_html=True)


# =====================================================================================
# PAGES
# =====================================================================================
def page_overview():
    inject_css()
    df, X, feats, y, pred = require_fleet()
    hero(APP_NAME, t("tagline"), [t("chip_fl"), t("chip_pdm"), t("chip_priv"), t("chip_sec"), t("chip_data")])

    n = len(df)
    counts = df["status"].value_counts()
    kpi_row([
        (t("engines"), str(n), "#3E63DD"),
        (f"{EMOJI['critical']} {t('critical')}", str(int(counts.get("critical", 0))), COLORS["critical"]),
        (f"{EMOJI['warning']} {t('warning')}", str(int(counts.get("warning", 0))), COLORS["warning"]),
        (f"{EMOJI['ok']} {t('ok')}", str(int(counts.get("ok", 0))), COLORS["ok"]),
        (t("kpi_mean_rul"), f"{df['pred'].mean():.0f}", "#0E7C86", t("cycles")),
    ])

    st.markdown(f"### {t('how_title')}")
    steps = [("1", "step1_t", "step1_d"), ("2", "step2_t", "step2_d"), ("3", "step3_t", "step3_d"), ("4", "step4_t", "step4_d")]
    html = "<div class='eg-flow'>"
    for i, (num, tk, dk) in enumerate(steps):
        html += (f"<div class='eg-step'><div class='eg-step-n'>{num}</div><div class='eg-step-t'>{t(tk)}</div>"
                 f"<div class='eg-step-d'>{t(dk)}</div></div>")
        if i < len(steps) - 1:
            html += "<div class='eg-arrow'>➜</div>"
    st.markdown(html + "</div>", unsafe_allow_html=True)

    left, right = st.columns([1, 1])
    with left:
        st.markdown(f"### {t('key_results')}")
        central, local, fed = read_json("central.json"), read_json("local.json"), read_json("fedavg.json")
        items = []
        if local:
            items.append((t("local_only"), f"{local['mean_test_rmse']:.2f}", "#E5484D"))
        if fed:
            items.append((t("federated"), f"{fed['test_rmse']:.2f}", "#0E7C86"))
        if central:
            items.append((t("centralized"), f"{central['test_rmse']:.2f}", "#3E63DD"))
        if items:
            kpi_row(items)
            st.caption(t("key_results_caption"))
        else:
            st.info(t("not_run_yet"))
    with right:
        st.markdown(f"### {t('alerts_title')}")
        top = df[df["status"] != "ok"].sort_values("pred").head(5)
        if top.empty:
            st.success(t("no_alerts"))
        for _, r in top.iterrows():
            st.markdown(f"<div class='eg-alert'><span><b>{t('engine')} {int(r['engine'])}</b> · "
                        f"{r['pred']:.0f} {t('cycles')}</span>{badge(r['status'])}</div>", unsafe_allow_html=True)
    footer()


def page_fleet():
    inject_css()
    df, X, feats, y, pred = require_fleet()
    page_header(t("fleet_title"), t("fleet_sub"))
    counts = df["status"].value_counts()
    kpi_row([
        (t("engines"), str(len(df)), "#3E63DD"),
        (f"{EMOJI['critical']} {t('critical')}", str(int(counts.get("critical", 0))), COLORS["critical"]),
        (f"{EMOJI['warning']} {t('warning')}", str(int(counts.get("warning", 0))), COLORS["warning"]),
        (f"{EMOJI['ok']} {t('ok')}", str(int(counts.get("ok", 0))), COLORS["ok"]),
        (t("rmse"), f"{rmse(y, pred):.2f}", "#6E56CF", t("lower_better")),
    ])
    df["label"] = df["status"].map(lambda s: t(s))
    cmap = {t(s): COLORS[s] for s in COLORS}

    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown(f"#### {t('status_dist')}")
        fig = px.pie(df, names="label", hole=0.62, color="label", color_discrete_map=cmap)
        fig.update_traces(textinfo="value", sort=False)
        show(fig)
    with c2:
        st.markdown(f"#### {t('rul_by_engine')}")
        order = df.sort_values("pred")
        fig = px.bar(order, x=order["engine"].astype(str), y="pred", color="label", color_discrete_map=cmap,
                     labels={"x": t("engine"), "pred": t("predicted_rul"), "label": t("status")})
        fig.update_xaxes(type="category", categoryorder="array", categoryarray=order["engine"].astype(str).tolist(),
                         showticklabels=False)
        show(fig)

    c3, c4 = st.columns(2)
    with c3:
        st.markdown(f"#### {t('pred_vs_actual')}")
        fig = px.scatter(df, x="actual", y="pred", color="label", color_discrete_map=cmap, hover_data=["engine", "error"],
                         labels={"actual": t("actual_rul"), "pred": t("predicted_rul"), "label": t("status")})
        fig.add_trace(go.Scatter(x=[0, 125], y=[0, 125], mode="lines", name=t("perfect"),
                                 line=dict(dash="dash", color="gray")))
        show(fig)
    with c4:
        st.markdown(f"#### {t('engines_table')}")
        chosen = st.multiselect(t("filter_status"), list(COLORS), default=list(COLORS), format_func=lambda s: f"{EMOJI[s]} {t(s)}")
        view = df[df["status"].isin(chosen)].sort_values("pred").copy()
        table = pd.DataFrame({
            t("engine"): view["engine"], t("predicted_rul"): view["pred"],
            t("status"): view["status"].map(lambda s: f"{EMOJI[s]} {t(s)}"),
            t("action"): view["status"].map(lambda s: t("act_" + s)),
            t("actual_rul"): view["actual"], t("error"): view["error"],
        })
        st.dataframe(table, hide_index=True, height=330, column_config={
            t("predicted_rul"): st.column_config.ProgressColumn(t("predicted_rul"), min_value=0, max_value=125, format="%.0f"),
        }, **stretch(st.dataframe))
        st.download_button(t("download_report"), table.to_csv(index=False).encode("utf-8-sig"),
                           file_name="engineguard_maintenance_report.csv", mime="text/csv", **stretch(st.download_button))
    footer()


def page_engine():
    inject_css()
    df, X, feats, y, pred = require_fleet()
    page_header(t("engine_title"), t("engine_sub"))
    crit, warn = thresholds()
    default_idx = int(df["pred"].idxmin())
    engine = st.selectbox(t("select_engine"), df["engine"].tolist(), index=default_idx,
                          format_func=lambda e: f"{EMOJI[df.loc[e - 1, 'status']]}  {t('engine')} {e}  ·  {df.loc[e - 1, 'pred']:.0f} {t('cycles')}")
    row = df[df["engine"] == engine].iloc[0]
    status = row["status"]

    left, right = st.columns([1, 2])
    with left:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=float(row["pred"]),
            title={"text": t("gauge_title")},
            gauge={"axis": {"range": [0, 125]}, "bar": {"color": "#1f2937", "thickness": 0.25},
                   "steps": [{"range": [0, crit], "color": COLORS["critical"]},
                             {"range": [crit, warn], "color": COLORS["warning"]},
                             {"range": [warn, 125], "color": COLORS["ok"]}]}))
        st.plotly_chart(style_fig(gauge, 300), **stretch(st.plotly_chart))
        st.markdown(badge(status), unsafe_allow_html=True)
        st.markdown(f"**{t('action')}:** {t('act_' + status)}")
        kpi_row([(t("actual_rul"), f"{row['actual']:.0f}", "#3E63DD"),
                 (t("error"), f"{row['error']:+.1f}", "#6E56CF", t("cycles"))])
        st.caption(t("test_label_note"))
    with right:
        chosen = st.multiselect(t("sensors"), feats, default=feats[:4])
        with_fleet = st.checkbox(t("compare_fleet"), value=False)
        if not chosen:
            st.info(t("pick_sensor"))
        else:
            window = X[engine - 1]
            steps = np.arange(-len(window) + 1, 1)
            fig = go.Figure()
            for i, s in enumerate(chosen):
                j = feats.index(s)
                color = PALETTE[i % len(PALETTE)]
                fig.add_trace(go.Scatter(x=steps, y=window[:, j], name=s, mode="lines", line=dict(color=color, width=2.5)))
                if with_fleet:
                    fig.add_trace(go.Scatter(x=steps, y=X[:, :, j].mean(axis=0), name=f"{s} ({t('fleet_avg')})",
                                             mode="lines", line=dict(color=color, width=1.5, dash="dot")))
            fig.update_xaxes(title=t("cycle_axis"))
            fig.update_yaxes(title=t("value_axis"))
            st.markdown(f"#### {t('last_cycles', n=len(window))}")
            show(fig)
    footer()


@st.cache_resource(show_spinner=False)
def _load_quick(stamp_model: float, stamp_grid: float):
    """بيرجّع dict فيه meta و sample ودالة estimate(flights, temp_c) -> (lo, mid, hi)، أو None."""
    if os.path.exists(QUICK_MODEL):                       # محلياً: النموذج الكامل
        try:
            import joblib
            b = joblib.load(QUICK_MODEL)
            models, meta, sample = b["models"], b["meta"], b["sample"]
            cap, feats = float(meta["rul_cap"]), meta["features"]

            def estimate(flights, temp_c):
                X = pd.DataFrame({"cycle": np.atleast_1d(flights).astype(float),
                                  "temp_c": np.atleast_1d(temp_c).astype(float)})[feats]
                p10, p50, p90 = (np.clip(models[k].predict(X), 0, cap) for k in ("q10", "q50", "q90"))
                return np.minimum(p10, p50), p50, np.maximum(p90, p50)

            return {"meta": meta, "sample": sample, "estimate": estimate}
        except Exception:
            pass                                          # نجرّب الجدول الجاهز
    if os.path.exists(QUICK_GRID):                        # على الاستضافة: جدول قيم جاهز (من غير scikit-learn)
        g = np.load(QUICK_GRID, allow_pickle=False)
        meta = json.loads(str(g["meta_json"]))
        fl, tp = g["flights"].astype(float), g["temps"].astype(float)
        q10, q50, q90 = g["q10"], g["q50"], g["q90"]
        sample = {"cycle": g["s_cycle"], "temp_c": g["s_temp_c"], "rul": g["s_rul"]}

        def estimate(flights, temp_c):
            i = np.clip(np.round((np.atleast_1d(flights).astype(float) - fl[0]) / (fl[1] - fl[0])).astype(int), 0, len(fl) - 1)
            j = np.clip(np.round((np.atleast_1d(temp_c).astype(float) - tp[0]) / (tp[1] - tp[0])).astype(int), 0, len(tp) - 1)
            lo, mid, hi = q10[i, j], q50[i, j], q90[i, j]
            return np.minimum(lo, mid), mid, np.maximum(hi, mid)

        return {"meta": meta, "sample": sample, "estimate": estimate}
    return None


def page_quick():
    inject_css()
    page_header(t("quick_title"), t("quick_sub"))
    bundle = _load_quick(mtime(QUICK_MODEL), mtime(QUICK_GRID))
    if bundle is None:
        st.info(t("quick_missing"))
        footer()
        return
    meta, sample, estimate = bundle["meta"], bundle["sample"], bundle["estimate"]
    cap = float(meta["rul_cap"])

    # ---- inputs
    default_temp = float(np.median(sample["temp_c"]))
    default_flights = int(meta["mean_life"] * 0.6)
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        flights = c1.number_input(t("in_flights"), min_value=1, max_value=2000, value=default_flights, step=1, key="q_flights")
        hours = c2.number_input(t("in_hours"), min_value=1.0, max_value=200000.0, value=float(default_flights * 2),
                                step=10.0, key="q_hours")
        unit = c3.radio(t("temp_unit"), ["C", "F"], format_func=lambda u: "°C" if u == "C" else "°F", horizontal=True, key="q_unit")
        dv = default_temp if unit == "C" else default_temp * 1.8 + 32
        temp_in = c3.number_input(t("in_temp"), value=float(round(dv)), step=1.0, key=f"q_temp_{unit}")
    temp_c = float(temp_in) if unit == "C" else (float(temp_in) - 32) / 1.8

    issues = []
    if flights > meta["cycle_max"]:
        issues.append(t("issue_flights", v=meta["cycle_max"]))
    if not (meta["temp_min"] <= temp_c <= meta["temp_max"]):
        issues.append(t("issue_temp", lo=f"{meta['temp_min']:.0f}", hi=f"{meta['temp_max']:.0f}"))
    if issues:
        st.warning(" ".join(issues) + " " + t("unreliable"))

    # ---- estimate
    lo, mid, hi = (float(v[0]) for v in estimate(flights, temp_c))
    hpf = hours / flights
    crit, warn = thresholds()
    status = "critical" if mid <= crit else ("warning" if mid <= warn else "ok")
    cap_txt = lambda v: f"≥ {cap:.0f}" if v >= cap - 0.5 else f"{v:.0f}"

    left, right = st.columns([2, 1])
    with left:
        kpi_row([
            (t("rem_flights"), cap_txt(mid), COLORS[status], f"{t('likely_range')}: {cap_txt(lo)} – {cap_txt(hi)}"),
            (t("rem_hours"), f"{mid * hpf:,.0f}", "#3E63DD", f"{t('likely_range')}: {lo * hpf:,.0f} – {hi * hpf:,.0f}"),
            (t("hpf"), f"{hpf:.2f}", "#6E56CF", t("hours_unit")),
        ])
        st.markdown(badge(status), unsafe_allow_html=True)
        st.markdown(f"**{t('action')}:** {t('act_' + status)}")
        if status != "ok":
            st.info(t("plan_before", f=f"{lo:.0f}", h=f"{lo * hpf:,.0f}"))
    with right:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=mid, title={"text": t("rem_flights")},
            gauge={"axis": {"range": [0, cap]}, "bar": {"color": "#1f2937", "thickness": 0.25},
                   "steps": [{"range": [0, crit], "color": COLORS["critical"]},
                             {"range": [crit, warn], "color": COLORS["warning"]},
                             {"range": [warn, cap], "color": COLORS["ok"]}]}))
        st.plotly_chart(style_fig(gauge, 250), **stretch(st.plotly_chart))

    # ---- what-if
    st.markdown(f"### {t('whatif')}")
    w1, w2 = st.columns(2)

    def band_fig(xs, lo_, mid_, hi_, x_now, y_now, xtitle):
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=xs, y=hi_, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=xs, y=lo_, mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor="rgba(14,124,134,.18)", name=t("band"), hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=xs, y=mid_, mode="lines", line=dict(color="#0E7C86", width=3), name=t("median")))
        fig.add_trace(go.Scatter(x=[x_now], y=[y_now], mode="markers", name=t("your_engine"),
                                 marker=dict(size=14, color=COLORS[status], symbol="star", line=dict(width=1, color="white"))))
        fig.update_xaxes(title=xtitle)
        fig.update_yaxes(title=t("rem_axis"), range=[0, cap + 5])
        return fig

    with w1:
        st.markdown(f"#### {t('vs_temp')}")
        temps = np.linspace(meta["temp_min"], meta["temp_max"], 60)
        l_, m_, h_ = estimate(np.full(60, flights), temps)
        show(band_fig(temps, l_, m_, h_, temp_c, mid, t("temp_axis")))
    with w2:
        st.markdown(f"#### {t('vs_flights')}")
        fl = np.linspace(1, meta["cycle_max"], 80)
        l_, m_, h_ = estimate(fl, np.full(80, temp_c))
        show(band_fig(fl, l_, m_, h_, flights, mid, t("flights_axis")))

    # ---- where does this engine sit
    with st.expander(t("map_title")):
        fig = go.Figure(go.Scatter(
            x=sample["cycle"], y=sample["temp_c"], mode="markers",
            marker=dict(size=5, color=sample["rul"], colorscale="RdYlGn", cmin=0, cmax=cap, opacity=0.55,
                        colorbar=dict(title=t("rem_axis"))), name="train", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[flights], y=[temp_c], mode="markers", name=t("your_engine"),
                                 marker=dict(size=16, color="#1f2937", symbol="star", line=dict(width=1.5, color="white"))))
        fig.update_xaxes(title=t("flights_axis"))
        fig.update_yaxes(title=t("temp_axis"))
        show(fig)

    # ---- accuracy
    st.markdown(f"### {t('quick_acc_title')}")
    names = {"Mean baseline": "qm_mean", "Flights only": "qm_flights", "Flights + temperature": "qm_both"}
    rows = [{t("col_model"): t(names[m["model"]]), t("rmse"): round(m["test_rmse"], 2)} for m in meta["metrics"] if m["model"] in names]
    gru = read_json("central.json")
    if gru:
        rows.append({t("col_model"): t("qm_gru"), t("rmse"): round(gru["test_rmse"], 2)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, **stretch(st.dataframe))
    st.caption(t("quick_acc_note"))
    st.caption(t("quick_limits"))
    footer()


def page_lab():
    inject_css()
    page_header(t("lab_title"), t("lab_sub"))
    tab1, tab2 = st.tabs([t("tab_cmp"), t("tab_prox")])

    with tab1:
        central, local, fed = read_json("central.json"), read_json("local.json"), read_json("fedavg.json")
        rows = []
        if local:
            rows.append((t("local_only"), local["mean_test_rmse"], local["mean_test_score"], "#E5484D"))
        if fed:
            rows.append((t("federated"), fed["test_rmse"], fed["test_score"], "#0E7C86"))
        if central:
            rows.append((t("centralized"), central["test_rmse"], central["test_score"], "#3E63DD"))
        if not rows:
            st.info(t("not_run_yet"))
        else:
            kpi_row([(n, f"{r:.2f}", c, t("lower_better")) for n, r, _, c in rows])
            c1, c2 = st.columns(2)
            for col, idx, title in ((c1, 1, t("rmse")), (c2, 2, t("score"))):
                fig = go.Figure(go.Bar(x=[r[0] for r in rows], y=[r[idx] for r in rows],
                                       marker_color=[r[3] for r in rows], text=[f"{r[idx]:.2f}" if idx == 1 else f"{r[idx]:.0f}" for r in rows],
                                       textposition="outside"))
                fig.update_yaxes(title=title)
                with col:
                    show(fig)
        if fed and fed.get("history"):
            st.markdown(f"#### {t('convergence')}")
            h = fed["history"]
            fig = go.Figure(go.Scatter(x=h["round"], y=h["test_rmse"], mode="lines+markers", name=t("federated"),
                                       line=dict(color="#0E7C86", width=3)))
            if central:
                fig.add_hline(y=central["test_rmse"], line_dash="dash", line_color="#3E63DD", annotation_text=t("centralized"))
            if local:
                fig.add_hline(y=local["mean_test_rmse"], line_dash="dash", line_color="#E5484D", annotation_text=t("local_only"))
            fig.update_xaxes(title=t("round"))
            fig.update_yaxes(title=t("rmse"))
            show(fig)
        if local and fed:
            st.markdown(f"#### {t('per_client')}")
            lc = pd.DataFrame(local["clients"])
            table = pd.DataFrame({t("client"): lc["client"], t("client_engines"): lc["engines"],
                                  t("local_rmse"): lc["test_rmse"].round(2), t("fed_rmse"): round(fed["test_rmse"], 2),
                                  t("improvement"): (lc["test_rmse"] - fed["test_rmse"]).round(2)})
            fig = go.Figure()
            fig.add_trace(go.Bar(x=table[t("client")].astype(str), y=table[t("local_rmse")], name=t("local_rmse"), marker_color="#E5484D"))
            fig.add_trace(go.Bar(x=table[t("client")].astype(str), y=table[t("fed_rmse")], name=t("fed_rmse"), marker_color="#0E7C86"))
            fig.update_layout(barmode="group")
            fig.update_yaxes(title=t("rmse"))
            c1, c2 = st.columns([3, 2])
            with c1:
                show(fig)
            with c2:
                st.dataframe(table, hide_index=True, **stretch(st.dataframe))
                st.caption(t("lab_note_clients"))

    with tab2:
        prox = read_json("fedprox_experiments.json")
        if not prox:
            st.info(t("not_run_yet"))
        else:
            pdf = pd.DataFrame(prox.values())
            pdf["method"] = pdf["mu"].map(lambda m: "FedAvg" if m == 0 else f"FedProx (μ={m})")
            g = pdf.groupby(["alpha", "method"], as_index=False)["last5_rmse"].mean()
            fig = px.bar(g, x=g["alpha"].astype(str), y="last5_rmse", color="method", barmode="group",
                         labels={"x": t("alpha_lbl"), "last5_rmse": t("rmse"), "method": t("method")}, text_auto=".2f")
            show(fig)
            st.caption(t("prox_note"))
    footer()


def page_security():
    inject_css()
    page_header(t("sec_title"), t("sec_sub"))
    df = read_csv("attacks_table.csv")
    if df is None:
        st.info(t("not_run_yet"))
        footer()
        return
    attacks = [a for a in df["attack"].unique() if a != "none"]
    defenses = [d for d in DEFENSE_ORDER if d in set(df["defense"])]
    c1, c2, c3 = st.columns([2, 1, 1])
    attack = c1.radio(t("attack"), attacks, format_func=lambda a: t("attack_" + a), horizontal=True)
    metric = c2.radio(t("metric"), ["rmse", "score"], format_func=lambda m: t("metric_" + m), horizontal=True)
    log = c3.checkbox(t("log_scale"), value=True)

    base = df[df["attack"] == "none"]
    sub = df[df["attack"] == attack]
    fig = go.Figure()
    for i, d in enumerate(defenses):
        b = base[base["defense"] == d]
        s = sub[sub["defense"] == d].sort_values("malicious_pct")
        xs = [0] * len(b) + s["malicious_pct"].tolist()
        ys = b[metric].tolist() + s[metric].tolist()
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", name=t("def_" + d),
                                 line=dict(color=PALETTE[i % len(PALETTE)], width=3 if d == "fedavg" else 2,
                                           dash="dash" if d == "fedavg" else "solid")))
    fig.update_xaxes(title=t("malicious_pct"), tickvals=[0] + sorted(sub["malicious_pct"].unique().tolist()))
    fig.update_yaxes(title=t("metric_" + metric), type="log" if log else "linear")

    worst = int(sub["malicious_pct"].max())
    at_worst = sub[sub["malicious_pct"] == worst]
    fa = at_worst[at_worst["defense"] == "fedavg"][metric]
    others = at_worst[at_worst["defense"] != "fedavg"].sort_values(metric)
    left, right = st.columns([3, 1])
    with left:
        show(fig)
    with right:
        st.markdown(f"**{t('sec_kpi', pct=worst)}**")
        fmt = (lambda v: f"{v:.1f}") if metric == "rmse" else (lambda v: f"{v:.0f}")
        if len(fa):
            st.markdown(kpi(t("sec_kpi_fedavg"), fmt(fa.iloc[0]), COLORS["critical"]), unsafe_allow_html=True)
        if len(others):
            best = others.iloc[0]
            st.markdown(kpi(t("sec_kpi_best", name=t("def_" + best["defense"])), fmt(best[metric]), COLORS["ok"]),
                        unsafe_allow_html=True)

    st.markdown(f"#### {t('heatmap_title')} — {t('attack_' + attack)}")
    allp = pd.concat([base.assign(malicious_pct=0), sub])
    piv = allp.pivot_table(index="defense", columns="malicious_pct", values=metric).reindex(defenses)
    hm = go.Figure(go.Heatmap(z=piv.values, x=[f"{c}%" for c in piv.columns], y=[t("def_" + d) for d in piv.index],
                              colorscale="RdYlGn_r", text=np.round(piv.values, 1), texttemplate="%{text}",
                              colorbar=dict(title=t("metric_" + metric))))
    hm.update_xaxes(title=t("malicious_pct"))
    show(hm)
    st.caption(t("sec_note"))

    e1, e2 = st.columns(2)
    with e1:
        with st.expander(t("threats_title"), expanded=True):
            for a in attacks:
                st.markdown(f"**{t('attack_' + a)}** — {t('attack_' + a + '_d')}")
    with e2:
        with st.expander(t("defenses_title"), expanded=True):
            for d in defenses:
                if TR.get("def_" + d + "_d"):
                    st.markdown(f"**{t('def_' + d)}** — {t('def_' + d + '_d')}")
    footer()


def page_privacy():
    inject_css()
    page_header(t("priv_title"), t("priv_sub"))
    tab1, tab2, tab3 = st.tabs([t("tab_dp"), t("tab_comm"), t("tab_scale")])

    with tab1:
        dp = read_csv("dp_table.csv")
        if dp is None:
            st.info(t("not_run_yet"))
        else:
            dp = dp.copy()
            noisy = dp[dp["noise_multiplier"].notna() & (dp["noise_multiplier"] > 0) & np.isfinite(dp["epsilon"].astype(float))]
            fig = go.Figure(go.Scatter(x=noisy["epsilon"], y=noisy["test_rmse"], mode="lines+markers+text",
                                       text=[f"σ={n:g}" for n in noisy["noise_multiplier"]], textposition="top center",
                                       line=dict(color="#6E56CF", width=3), name="DP-SGD"))
            base = dp[dp["noise_multiplier"].isna()]
            clip = dp[(dp["noise_multiplier"] == 0)]
            if len(base):
                fig.add_hline(y=float(base["test_rmse"].iloc[0]), line_dash="dash", line_color=COLORS["ok"], annotation_text=t("dp_no_dp"))
            if len(clip):
                fig.add_hline(y=float(clip["test_rmse"].iloc[0]), line_dash="dot", line_color=COLORS["warning"], annotation_text=t("dp_clip"))
            fig.update_xaxes(title=t("epsilon"), type="log")
            fig.update_yaxes(title=t("rmse"))
            c1, c2 = st.columns([3, 2])
            with c1:
                show(fig)
            with c2:
                table = pd.DataFrame({t("dp_setting"): dp["setting"], t("dp_noise"): dp["noise_multiplier"],
                                      "ε": dp["epsilon"].map(lambda e: "∞" if pd.notna(e) and np.isinf(float(e)) else ("-" if pd.isna(e) else f"{float(e):.1f}")),
                                      t("rmse"): dp["test_rmse"].round(2)})
                st.dataframe(table, hide_index=True, **stretch(st.dataframe))
            st.caption(t("dp_caption"))

    with tab2:
        cm = read_csv("compression_table.csv")
        if cm is None:
            st.info(t("not_run_yet"))
        else:
            fig = go.Figure()
            for i, r in cm.iterrows():
                fig.add_trace(go.Scatter(x=[r["upload_mb"]], y=[r["rmse"]], mode="markers+text", name=r["method"],
                                         text=[f"{r['compression_x']:.1f}×"], textposition="top center",
                                         marker=dict(size=16, color=PALETTE[i % len(PALETTE)])))
            fig.update_xaxes(title=t("upload_mb"), type="log")
            fig.update_yaxes(title=t("rmse"))
            c1, c2 = st.columns([3, 2])
            with c1:
                show(fig)
            with c2:
                table = pd.DataFrame({t("method"): cm["method"], t("upload_mb"): cm["upload_mb"].round(1),
                                      t("compression_x"): cm["compression_x"].round(1).map(lambda v: f"{v:g}×"),
                                      t("rmse"): cm["rmse"].round(2)})
                st.dataframe(table, hide_index=True, **stretch(st.dataframe))
            st.caption(t("comm_caption"))

    with tab3:
        sc = read_csv("clients_scaling.csv")
        if sc is None:
            st.info(t("not_run_yet"))
        else:
            fig = go.Figure(go.Scatter(x=sc["n_clients"], y=sc["rmse_mean"], mode="lines+markers",
                                       error_y=dict(type="data", array=sc["rmse_std"].fillna(0), visible=True),
                                       line=dict(color="#0E7C86", width=3)))
            fig.update_xaxes(title=t("n_clients"), tickvals=sc["n_clients"].tolist())
            fig.update_yaxes(title=t("rmse"))
            show(fig)
            st.caption(t("scale_caption"))
    footer()


def page_about():
    inject_css()
    hero(t("about_title"), t("tagline"), [t("chip_fl"), t("chip_pdm"), t("chip_priv"), t("chip_sec"), t("chip_data")])
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"### {t('about_problem_t')}")
        st.write(t("about_problem"))
        st.markdown(f"### {t('about_solution_t')}")
        st.write(t("about_solution"))
        st.markdown(f"### {t('about_method_t')}")
        st.markdown(t("about_method"))
    with c2:
        st.markdown(f"### {t('about_limits_t')}")
        st.markdown(t("about_limits"))
        st.markdown(f"### {t('about_data_t')}")
        st.markdown(t("about_refs"))
        st.markdown(f"### {t('about_stack_t')}")
        st.markdown("Python · PyTorch · Opacus · Pandas · NumPy · Plotly · Streamlit")
    st.markdown(f"### {t('about_team_t')}")
    L = lang()
    st.markdown(f"**{t('graduation_project')}** — {TEAM['university'][L]} · {TEAM['department'][L]} · {TEAM['year']}")
    st.markdown(f"**{t('supervisor')}:** {TEAM['supervisor'][L]}")
    st.markdown(" · ".join(TEAM["members"]))
    footer()


# =====================================================================================
# APP
# =====================================================================================
def sidebar():
    st.session_state.setdefault("lang", "en")
    st.session_state.setdefault("crit", 30)
    st.session_state.setdefault("warn", 60)
    with st.sidebar:
        st.markdown(f"## 🛡️ {APP_NAME}")
        st.radio(t("language"), ["en", "ar"], format_func=lambda c: "English" if c == "en" else "العربية",
                 key="lang", horizontal=True)
        models = available_models()
        if models:
            if st.session_state.get("model_name") not in models:
                st.session_state["model_name"] = next(iter(models))
            labels = {k: t("model_" + k) for k in models}      # نحسب الأسماء مرة واحدة في كل تشغيل
            st.selectbox(t("model"), list(models), format_func=labels.get, key="model_name")
        st.markdown(f"**{t('thresholds')}**")
        st.slider(t("crit_label"), 5, 60, key="crit")
        st.session_state["warn"] = max(int(st.session_state["warn"]), int(st.session_state["crit"]) + 1)
        st.slider(t("warn_label"), int(st.session_state["crit"]) + 1, 120, key="warn")
        st.caption(t("rul_cap_note"))


def main():
    st.set_page_config(page_title=APP_NAME, page_icon="🛡️", layout="wide")
    sidebar()
    pages = [
        st.Page(page_overview, title=t("nav_overview"), icon="🏠", url_path="overview", default=True),
        st.Page(page_fleet, title=t("nav_fleet"), icon="🛫", url_path="fleet"),
        st.Page(page_engine, title=t("nav_engine"), icon="🔧", url_path="engine"),
        st.Page(page_quick, title=t("nav_quick"), icon="⚡", url_path="quick"),
        st.Page(page_lab, title=t("nav_lab"), icon="🧪", url_path="lab"),
        st.Page(page_security, title=t("nav_security"), icon="🛡️", url_path="security"),
        st.Page(page_privacy, title=t("nav_privacy"), icon="🔒", url_path="privacy"),
        st.Page(page_about, title=t("nav_about"), icon="ℹ️", url_path="about"),
    ]
    try:
        nav = st.navigation(pages, position="top")
    except TypeError:          # إصدارات Streamlit القديمة مفيهاش position
        nav = st.navigation(pages)
    nav.run()


if __name__ == "__main__":
    main()

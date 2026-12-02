import { useEffect, useRef, useState } from "react";
import { useLocation } from "react-router-dom";
import { Languages, Menu, RotateCcw, SlidersHorizontal } from "lucide-react";
import { api } from "../services/api.js";
import { useApi } from "../hooks/useApi.js";
import { useSettings } from "../context/SettingsContext.jsx";
import { NAV } from "./Sidebar.jsx";

function ThresholdsPopover() {
  const { t, critical, warning, setThresholds, resetThresholds } = useSettings();
  const [open, setOpen] = useState(false);
  const ref = useRef(null);

  useEffect(() => {
    if (!open) return undefined;
    const onDown = (e) => ref.current && !ref.current.contains(e.target) && setOpen(false);
    const onKey = (e) => e.key === "Escape" && setOpen(false);
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  return (
    <div className="pop-wrap" ref={ref}>
      <button className="btn" onClick={() => setOpen((o) => !o)} aria-expanded={open} aria-label={t("thresholds")}>
        <SlidersHorizontal size={16} />
        <bdi dir="ltr">
          {critical} / {warning}
        </bdi>
      </button>
      {open && (
        <div className="popover" role="dialog" aria-label={t("thresholds")}>
          <div className="card-title" style={{ marginBottom: 12 }}>
            {t("thresholds")}
          </div>
          <div className="stack" style={{ gap: 12 }}>
            <div className="field">
              <label htmlFor="thr-crit">{t("crit_label")}</label>
              <input id="thr-crit" className="input" type="number" min="1" max="500" value={critical}
                onChange={(e) => setThresholds(e.target.value, warning)} />
            </div>
            <div className="field">
              <label htmlFor="thr-warn">{t("warn_label")}</label>
              <input id="thr-warn" className="input" type="number" min="2" max="1000" value={warning}
                onChange={(e) => setThresholds(critical, e.target.value)} />
            </div>
            <p className="small muted">{t("rul_cap_note")}</p>
            <button className="btn ghost" onClick={resetThresholds}>
              <RotateCcw size={14} /> {t("reset")}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

export default function Topbar({ onMenu }) {
  const { t, lang, setLang, model, setModel } = useSettings();
  const { pathname } = useLocation();
  const { data } = useApi((o) => api.models(o), []);
  const models = data?.models ?? [];
  const current = NAV.find((n) => (n.end ? pathname === n.to : pathname.startsWith(n.to)));

  return (
    <header className="topbar">
      <button className="btn icon menu-btn" onClick={onMenu} aria-label={t("menu")}>
        <Menu size={20} />
      </button>
      <div className="topbar-title">{current ? t(current.key) : "EngineGuard AI"}</div>
      <div className="topbar-actions">
        {models.length > 0 && (
          <select className="select-sm" aria-label={t("model")} value={models.includes(model) ? model : models[0]}
            onChange={(e) => setModel(e.target.value)}>
            {models.map((m) => (
              <option key={m} value={m}>
                {t(`model_${m}`)}
              </option>
            ))}
          </select>
        )}
        <ThresholdsPopover />
        <button className="btn" onClick={() => setLang(lang === "en" ? "ar" : "en")} aria-label={t("language")}>
          <Languages size={16} />
          <span>{lang === "en" ? "العربية" : "English"}</span>
        </button>
      </div>
    </header>
  );
}

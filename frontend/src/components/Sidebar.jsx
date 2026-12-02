import { NavLink } from "react-router-dom";
import { FlaskConical, Info, LayoutDashboard, Lock, Plane, Shield, ShieldCheck, Wrench, Zap } from "lucide-react";
import { useSettings } from "../context/SettingsContext.jsx";

export const NAV = [
  { to: "/", key: "nav_overview", icon: LayoutDashboard, end: true },
  { to: "/fleet", key: "nav_fleet", icon: Plane },
  { to: "/engine", key: "nav_engine", icon: Wrench },
  { to: "/quick", key: "nav_quick", icon: Zap },
  { to: "/lab", key: "nav_lab", icon: FlaskConical },
  { to: "/security", key: "nav_security", icon: ShieldCheck },
  { to: "/privacy", key: "nav_privacy", icon: Lock },
  { to: "/about", key: "nav_about", icon: Info },
];

export default function Sidebar({ open, apiUp }) {
  const { t } = useSettings();
  const status = apiUp === null ? "" : apiUp ? "up" : "down";
  return (
    <aside className={`sidebar${open ? " open" : ""}`} aria-label="Main navigation">
      <div className="brand">
        <div className="brand-mark">
          <Shield size={22} />
        </div>
        <div>
          <div className="brand-name">EngineGuard AI</div>
          <div className="brand-tag">{t("brand_tagline")}</div>
        </div>
      </div>
      <nav className="nav">
        {NAV.map(({ to, key, icon: Icon, end }) => (
          <NavLink key={to} to={to} end={end}>
            <Icon size={19} />
            <span>{t(key)}</span>
          </NavLink>
        ))}
      </nav>
      <div className="sidebar-footer">
        <div>
          <span className={`api-dot ${status}`} />
          {apiUp === null ? "…" : apiUp ? t("api_status_ok") : t("api_status_down")}
        </div>
        <div style={{ marginTop: 4 }}>{t("footer_credit", { year: new Date().getFullYear() })}</div>
      </div>
    </aside>
  );
}

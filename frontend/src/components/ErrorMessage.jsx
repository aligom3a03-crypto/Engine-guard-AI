import { RefreshCw, TriangleAlert, WifiOff } from "lucide-react";
import { useSettings } from "../context/SettingsContext.jsx";

export default function ErrorMessage({ error, onRetry }) {
  const { t } = useSettings();
  const network = error?.code === "network";
  const missing = error?.status === 503 || error?.code === "data_not_available";
  const text = network ? t("error_network") : missing ? t("error_data", { detail: error.message }) : error?.message || t("error_title");
  const Icon = network ? WifiOff : TriangleAlert;
  return (
    <div className="card center" role="alert">
      <Icon size={30} color="#a3262b" />
      <strong style={{ color: "var(--text)" }}>{t("error_title")}</strong>
      <p style={{ maxWidth: 520 }}>{text}</p>
      {onRetry && (
        <button className="btn primary" onClick={onRetry}>
          <RefreshCw size={15} /> {t("retry")}
        </button>
      )}
    </div>
  );
}

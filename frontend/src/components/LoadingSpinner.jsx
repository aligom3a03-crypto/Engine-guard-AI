import { useSettings } from "../context/SettingsContext.jsx";

export default function LoadingSpinner({ label }) {
  const { t } = useSettings();
  return (
    <div className="center" role="status" aria-live="polite">
      <div className="spinner" />
      <span>{label ?? t("loading")}</span>
    </div>
  );
}

import { Inbox } from "lucide-react";
import { useSettings } from "../context/SettingsContext.jsx";

export default function EmptyState({ message }) {
  const { t } = useSettings();
  return (
    <div className="card center">
      <Inbox size={30} />
      <strong style={{ color: "var(--text)" }}>{t("empty_title")}</strong>
      <p style={{ maxWidth: 520 }}>{message ?? t("not_run_yet")}</p>
    </div>
  );
}

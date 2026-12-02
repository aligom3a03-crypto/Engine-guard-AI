import { useSettings } from "../context/SettingsContext.jsx";
import { STATUS_COLORS } from "../utils/status.js";

export default function StatusBadge({ status }) {
  const { t } = useSettings();
  const c = STATUS_COLORS[status] ?? "#8a97a8";
  return (
    <span className="badge" style={{ color: c, background: `${c}1f`, borderColor: `${c}66` }}>
      {t(status)}
    </span>
  );
}

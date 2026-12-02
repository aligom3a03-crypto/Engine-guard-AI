import { CircleAlert, CircleCheck, Info, TriangleAlert } from "lucide-react";

const ICONS = { info: Info, warn: TriangleAlert, error: CircleAlert, success: CircleCheck };

export default function Notice({ kind = "info", children }) {
  const Icon = ICONS[kind];
  return (
    <div className={`notice ${kind}`} role={kind === "error" ? "alert" : "note"}>
      <Icon size={18} />
      <div>{children}</div>
    </div>
  );
}

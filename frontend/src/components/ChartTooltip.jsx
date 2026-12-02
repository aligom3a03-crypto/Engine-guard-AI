import { fmt } from "../utils/format.js";

/** Generic Recharts tooltip. `labelFormatter` formats the x value; `nameMap` renames series. */
export default function ChartTooltip({ active, payload, label, labelFormatter, nameMap = {}, digits = 1 }) {
  if (!active || !payload?.length) return null;
  const rows = payload.filter((p) => p.value !== undefined && p.value !== null && !p.hide && p.name !== "_base");
  return (
    <div className="tooltip">
      {label !== undefined && <b>{labelFormatter ? labelFormatter(label) : label}</b>}
      {rows.map((p) => (
        <div key={`${p.dataKey}-${p.name}`} style={{ color: p.color || p.fill }}>
          {nameMap[p.name] ?? p.name}: {typeof p.value === "number" ? fmt(p.value, digits) : p.value}
        </div>
      ))}
    </div>
  );
}

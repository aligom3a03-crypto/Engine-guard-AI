import { fmt } from "../utils/format.js";

const CX = 100;
const CY = 100;
const R = 78;

const polar = (value, max, r) => {
  const angle = Math.PI * (1 - Math.max(0, Math.min(1, value / max)));      // value 0 -> left, max -> right
  return [CX + r * Math.cos(angle), CY - r * Math.sin(angle)];
};

function arc(from, to, max) {
  const [x1, y1] = polar(from, max, R);
  const [x2, y2] = polar(to, max, R);
  return `M ${x1.toFixed(2)} ${y1.toFixed(2)} A ${R} ${R} 0 0 1 ${x2.toFixed(2)} ${y2.toFixed(2)}`;
}

/** Semicircular gauge. segments: [{ from, to, color }]. */
export default function Gauge({ value, max = 125, segments, label, valueText }) {
  const [nx, ny] = polar(value, max, R - 14);
  return (
    <div className="gauge" role="img" aria-label={`${label}: ${valueText ?? fmt(value, 0)}`}>
      <svg viewBox="0 0 200 128" width="100%" style={{ maxWidth: 320 }}>
        {segments.map((s) => (
          <path key={`${s.from}-${s.to}`} d={arc(s.from, Math.min(s.to, max), max)} stroke={s.color} strokeWidth="16" fill="none" />
        ))}
        <line x1={CX} y1={CY} x2={nx} y2={ny} stroke="#1f2937" strokeWidth="3.5" strokeLinecap="round" />
        <circle cx={CX} cy={CY} r="6" fill="#1f2937" />
        <text x={CX} y={CY + 24} textAnchor="middle" fontSize="22" fontWeight="700" fill="currentColor">
          {valueText ?? fmt(value, 0)}
        </text>
      </svg>
      <div className="small muted" style={{ marginTop: -4 }}>{label}</div>
    </div>
  );
}

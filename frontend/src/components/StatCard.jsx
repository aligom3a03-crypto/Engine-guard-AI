export default function StatCard({ label, value, sub, color = "#0E7C86", icon: Icon }) {
  return (
    <div className="kpi" style={{ borderTopColor: color }}>
      <div className="kpi-label">
        {Icon && <Icon size={15} />}
        {label}
      </div>
      <div className="kpi-value">{value}</div>
      {sub ? <div className="kpi-sub">{sub}</div> : null}
    </div>
  );
}
